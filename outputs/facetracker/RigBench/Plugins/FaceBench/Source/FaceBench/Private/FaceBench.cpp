#include "FaceBench.h"
#include "Animation/AnimInstanceProxy.h"
#include "Animation/AnimNodeBase.h"
#include "Animation/PoseAsset.h"
#include "Components/SkeletalMeshComponent.h"
#include "Editor.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/World.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Rendering/SkeletalMeshModel.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkeletalMeshLODRenderData.h"
#include "UObject/StrongObjectPtr.h"
#include "AssetCompilingManager.h"
#include "Rendering/SkinWeightVertexBuffer.h"
#if PLATFORM_WINDOWS
#include "Windows/WindowsHWrapper.h"
#endif

IMPLEMENT_MODULE(FDefaultModuleImpl, FaceBench)

namespace
{

// FaceBench reads the same header for offline batches and for live rig probes.
// The first column is "kind". Coefficient indices below exclude that column.
constexpr int32 ArkitCount = 52;
constexpr int32 JawOpenIndex = 17;
constexpr int32 MouthCloseIndex = 18;
constexpr int32 FirstRawColumn = 1 + ArkitCount;

// Wire layout shared with ue/live_rig.py. Slot 0 accepts raw MetaHuman inputs.
// Slots 1 and 2 accept any ARKit poses, including B's first-pass feedback.
constexpr int32 LiveSlots = 3;
constexpr int32 WeightStride = 512;
constexpr int32 HeaderWords = 16;
static_assert(sizeof(FVector3f) == 12, "FaceBench transfers packed float32 positions");
enum ELiveHeader : int32
{
    Ready,
    VertexCount,
    RawCount,
    CachedSkin,
    RequestMask,
    RequestId,
    ResponseId
};

// Both formats converge on the post-process blueprint's CTRL_expressions_* inputs.
// Build the name lookup and additive PA columns once for this invocation.
struct FFaceControlMapping
{
    TArray<int32> RawToControl;
    TArray<TArray<float>> PoseDeltas;
    TArray<int32> LipSealControls;

    int32 Bind(UPoseAsset* PoseAsset, const TArray<FString>& Labels, UFaceBenchAnim& Driver)
    {
        const auto Curves = PoseAsset->GetCurveFNames();
        TArray<int32> RawIndices;
        for (int32 Index = 0; Index < Curves.Num(); ++Index)
        {
            if (Curves[Index].ToString().StartsWith(TEXT("CTRL_expressions_")))
            {
                RawIndices.Add(Index);
                Driver.Keys.Add(Curves[Index]);
            }
        }
        Driver.Weights.SetNumZeroed(RawIndices.Num());

        for (int32 Channel = 0; Channel < ArkitCount; ++Channel)
        {
            auto& Delta = PoseDeltas.AddDefaulted_GetRef();
            Delta.SetNumZeroed(RawIndices.Num());
            if (Channel == MouthCloseIndex)
            {
                continue; // No standalone mouthClose pose in this PA.
            }
            const FString& Name = Labels[Channel + 1];
            const int32 Pose = PoseAsset->GetPoseIndexByName(FName(*Name));
            if (Pose < 0)
            {
                UE_LOG(LogTemp, Error, TEXT("Missing ARKit pose %s"), *Name);
                return 7;
            }
            const auto& Values = PoseAsset->GetCurveValues(Pose);
            for (int32 Index = 0; Index < RawIndices.Num(); ++Index)
            {
                Delta[Index] = Values[RawIndices[Index]];
            }
        }
        for (int32 Column = FirstRawColumn; Column < Labels.Num(); ++Column)
        {
            RawToControl.Add(Driver.Keys.IndexOfByKey(FName(*Labels[Column])));
        }

        for (auto Suffix : {TEXT("UL"), TEXT("UR"), TEXT("DL"), TEXT("DR")})
        {
            const FString Name = FString(TEXT("CTRL_expressions_mouthLipsTogether")) + Suffix;
            const int32 Index = Driver.Keys.IndexOfByKey(FName(*Name));
            if (Index < 0)
            {
                UE_LOG(LogTemp, Error, TEXT("Missing lip seal curve %s"), *Name);
                return 8;
            }
            LipSealControls.Add(Index);
        }
        return 0;
    }

    void Apply(UFaceBenchAnim& Driver, bool bRaw, const float* Values) const
    {
        TArray<float>& Controls = Driver.Weights;
        FMemory::Memzero(Controls.GetData(), Controls.Num() * sizeof(float));
        if (bRaw)
        {
            for (int32 Index = 0; Index < RawToControl.Num(); ++Index)
            {
                const int32 Dest = RawToControl[Index];
                if (Dest >= 0)
                {
                    Controls[Dest] = Values[Index];
                }
            }
            return;
        }
        for (int32 Channel = 0; Channel < ArkitCount; ++Channel)
        {
            const float Weight = Values[Channel];
            if (Weight <= 0)
            {
                continue;
            }
            const auto& Delta = PoseDeltas[Channel];
            for (int32 Index = 0; Index < Controls.Num(); ++Index)
            {
                Controls[Index] += Weight * Delta[Index];
            }
        }
        // Match the Live Link blueprint: closure is a fraction of current jaw travel.
        const float Jaw = Values[JawOpenIndex];
        const float Seal = Jaw > 0.f ? FMath::Clamp(Values[MouthCloseIndex] / Jaw, 0.f, 1.f) : 0.f;
        for (int32 Index : LipSealControls)
        {
            Controls[Index] = Seal;
        }
    }
};

#if PLATFORM_WINDOWS
// One private, local mapping per viewer. The first row uses raw weights,
// the next two use ARKit. Only a complete batch is returned to the renderer.
struct FLiveChannel
{
    void* Mapping = nullptr;
    void* Request = nullptr;
    void* Response = nullptr;
    void* Client = nullptr;
    int32* Header = nullptr;
    ~FLiveChannel()
    {
        if (Header)
        {
            ::UnmapViewOfFile(Header);
        }
        for (auto H : {Mapping, Request, Response, Client})
        {
            if (H)
            {
                ::CloseHandle(H);
            }
        }
    }
    bool Open(const FString& Name, int32 Pid, int32 N)
    {
        Mapping = ::OpenFileMappingW(FILE_MAP_WRITE, 0, *Name);
        Request = ::OpenEventW(SYNCHRONIZE, 0, *(Name + TEXT("_in")));
        Response = ::OpenEventW(EVENT_MODIFY_STATE, 0, *(Name + TEXT("_out")));
        Client = ::OpenProcess(SYNCHRONIZE, 0, (uint32)Pid);
        if (!Mapping || !Request || !Response || !Client)
        {
            return false;
        }
        Header = static_cast<int32*>(::MapViewOfFile(Mapping, FILE_MAP_WRITE, 0, 0,
                                                     HeaderWords * sizeof(int32) +
                                                         LiveSlots * WeightStride * sizeof(float) +
                                                         LiveSlots * N * sizeof(FVector3f)));
        return Header != nullptr;
    }
};

// LOD, topology and skin weights stay fixed. Cache nonzero influences once
// and check the result against the standard UE skinning path on startup.
struct FLiveSkin
{
    struct FInfluence
    {
        int32 Bone;
        float Weight;
    };
    TArray<FVector3f> Rest;
    TArray<int32> Start;
    TArray<FInfluence> Influences;
    bool Init(const FSkeletalMeshLODRenderData& Lod, const FSkinWeightVertexBuffer& Skin)
    {
        for (const auto& S : Lod.RenderSections)
        {
            if ((int32)S.BaseVertexIndex != Rest.Num())
            {
                return false;
            }
            for (uint32 i = 0; i < S.NumVertices; ++i)
            {
                int32 V = S.GetVertexBufferIndex() + i;
                Rest.Add(Lod.StaticVertexBuffers.PositionVertexBuffer.VertexPosition(V));
                Start.Add(Influences.Num());
                for (uint32 j = 0; j < Skin.GetMaxBoneInfluences(); ++j)
                {
                    uint16 W = Skin.GetBoneWeight(V, j);
                    if (!W)
                    {
                        continue;
                    }
                    int32 B = Skin.GetBoneIndex(V, j);
                    if (!S.BoneMap.IsValidIndex(B))
                    {
                        return false;
                    }
                    Influences.Add(FInfluence{(int32)S.BoneMap[B], W * (1.f / 65535.f)});
                }
            }
        }
        Start.Add(Influences.Num());
        return Rest.Num() == (int32)Lod.GetNumVertices();
    }
    void Apply(const TArray<FMatrix44f>& Bones, FVector3f* Out) const
    {
        for (int32 i = 0; i < Rest.Num(); ++i)
        {
            FVector3f V(0, 0, 0);
            for (int32 j = Start[i]; j < Start[i + 1]; ++j)
            {
                const auto& Inf = Influences[j];
                V += Bones[Inf.Bone].TransformPosition(Rest[i]) * Inf.Weight;
            }
            Out[i] = V;
        }
    }
};
#endif
class FDriverProxy final : public FAnimInstanceProxy
{
  public:
    FDriverProxy(UAnimInstance* I) : FAnimInstanceProxy(I) {}
    TArray<FName> Keys;
    TArray<float> Frame;
    void PreUpdate(UAnimInstance* I, float dt) override
    {
        FAnimInstanceProxy::PreUpdate(I, dt);
        auto* S = CastChecked<UFaceBenchAnim>(I);
        Keys = S->Keys;
        Frame = S->Weights;
    }
    bool Evaluate(FPoseContext& Result) override
    {
        Result.ResetToRefPose();
        for (int32 i = 0; i < Frame.Num(); ++i)
        {
            Result.Curve.Set(Keys[i], Frame[i]);
        }
        return true;
    }
};
} // namespace
FAnimInstanceProxy* UFaceBenchAnim::CreateAnimInstanceProxy()
{
    return new FDriverProxy(this);
}
void UFaceBenchAnim::DestroyAnimInstanceProxy(FAnimInstanceProxy* P)
{
    delete static_cast<FDriverProxy*>(P);
}

int32 UFaceBenchCommandlet::Main(const FString& Params)
{
    FString Input, Output;
    if (!FParse::Value(*Params, TEXT("Input="), Input) || !FParse::Value(*Params, TEXT("Output="), Output))
    {
        return 1;
    }
    TArray<FString> Rows, Labels;
    if (!FFileHelper::LoadFileToStringArray(Rows, *Input) || Rows.Num() < 2)
    {
        return 2;
    }
    Rows[0].ParseIntoArray(Labels, TEXT(","), false);
    if (Labels.Num() < FirstRawColumn || Labels[JawOpenIndex + 1] != TEXT("jawOpen") ||
        Labels[MouthCloseIndex + 1] != TEXT("mouthClose"))
    {
        UE_LOG(LogTemp, Error, TEXT("Invalid FaceBench channel order. Check tracking/channels.py."));
        return 3;
    }
    auto* FaceMesh = LoadObject<USkeletalMesh>(nullptr, TEXT("/MetaHumanCharacter/Face/SKM_Face.SKM_Face"));
    auto* PoseAsset = LoadObject<UPoseAsset>(
        nullptr,
        TEXT("/MetaHumanCharacter/Face/ARKit/PA_MetaHuman_ARKit_Mapping.PA_MetaHuman_ARKit_Mapping"));
    UClass* PostProcess = LoadClass<UAnimInstance>(
        nullptr, TEXT("/MetaHumanCharacter/Face/ABP_Face_PostProcess.ABP_Face_PostProcess_C"));
    if (!(FaceMesh && PoseAsset && PostProcess))
    {
        return 4;
    }
    FAssetCompilingManager::Get().FinishAllCompilation();
    auto* World = GEditor->GetEditorWorldContext().World();
    if (!World)
    {
        return 5;
    }
    TStrongObjectPtr<USkeletalMeshComponent> Mesh(NewObject<USkeletalMeshComponent>(GetTransientPackage()));
    auto* Component = Mesh.Get();
    Component->SetSkeletalMesh(FaceMesh);
    Component->SetForcedLOD(1);
    Component->VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
    Component->SetOverridePostProcessAnimBP(PostProcess);
    Component->SetAnimInstanceClass(UFaceBenchAnim::StaticClass());
    Component->RegisterComponentWithWorld(World);
    Component->InitAnim(true);
    auto* Anim = Cast<UFaceBenchAnim>(Component->GetAnimInstance());
    if (!Anim || !Component->GetPostProcessInstance())
    {
        UE_LOG(LogTemp, Error, TEXT("No anim instance or no postprocess"));
        return 6;
    }
    FFaceControlMapping Mapping;
    const int32 MappingError = Mapping.Bind(PoseAsset, Labels, *Anim);
    if (MappingError)
    {
        return MappingError;
    }

    // The .top stream is decoded by ue/mesh.py. Each section has five int32 fields.
    auto& Lod = FaceMesh->GetResourceForRendering()->LODRenderData[0];
    TArray<uint32> Indices;
    Lod.MultiSizeIndexContainer.GetIndexBuffer(Indices);
    auto& ImportIds = FaceMesh->GetImportedModel()->LODModels[0].MeshToImportVertexMap;
    TUniquePtr<FArchive> TopologyFile(IFileManager::Get().CreateFileWriter(*(Output + TEXT(".top"))));
    TUniquePtr<FArchive> PositionFile(IFileManager::Get().CreateFileWriter(*(Output + TEXT(".xyz"))));
    if (!TopologyFile || !PositionFile)
    {
        return 9;
    }
    int32 NumVertices = Lod.GetNumVertices(), IndexCount = Indices.Num(), ImportCount = ImportIds.Num(),
          SectionCount = Lod.RenderSections.Num();
    *TopologyFile << NumVertices << IndexCount << ImportCount << SectionCount;
    for (const auto& Sec : Lod.RenderSections)
    {
        int32 Mat = Sec.MaterialIndex, BaseIndex = Sec.BaseIndex, NumTriangles = Sec.NumTriangles,
              BaseVertex = Sec.BaseVertexIndex, SectionVertices = Sec.NumVertices;
        *TopologyFile << Mat << BaseIndex << NumTriangles << BaseVertex << SectionVertices;
    }
    TopologyFile->Serialize(Indices.GetData(), Indices.Num() * sizeof(uint32));
    TopologyFile->Serialize(ImportIds.GetData(), ImportIds.Num() * sizeof(int32));
    TopologyFile->Close();
    UE_LOG(LogTemp, Display,
           TEXT("FACEBENCH vertices %d, indices %d, ids %d, sections %d, curves %d, raw missing %d"),
           NumVertices, IndexCount, ImportCount, SectionCount, Anim->Keys.Num(),
           Mapping.RawToControl.FilterByPredicate([](int32 x) { return x < 0; }).Num());
    const auto* Skin = Lod.GetSkinWeightVertexBuffer();
    TArray<FMatrix44f> Matrices;
    TArray<FVector3f> Positions;
    auto EvaluatePose = [&]() {
        Component->TickAnimation(1.f / 30.f, false);
        Component->RefreshBoneTransforms();
        Component->FinalizeBoneTransform();
    };
    // All requests first run the CSV poses. A live session uses these as the
    // neutral mesh and per-channel finite differences before accepting requests.
    EvaluatePose();
    double Start = FPlatformTime::Seconds();
    for (int32 Row = 1; Row < Rows.Num(); ++Row)
    {
        TArray<FString> Tokens;
        Rows[Row].ParseIntoArray(Tokens, TEXT(","), false);
        if (Tokens.Num() != Labels.Num())
        {
            return 10;
        }
        const bool bRaw = Tokens[0] == TEXT("raw");
        if (!bRaw && Tokens[0] != TEXT("arkit"))
        {
            return 11;
        }
        TArray<float> Inputs;
        for (int32 j = 0; j < (bRaw ? Mapping.RawToControl.Num() : ArkitCount); ++j)
        {
            Inputs.Add(FCString::Atof(*Tokens[j + (bRaw ? FirstRawColumn : 1)]));
        }
        Mapping.Apply(*Anim, bRaw, Inputs.GetData());
        EvaluatePose();
        Matrices.Reset();
        Component->GetCurrentRefToLocalMatrices(Matrices, 0);
        Positions.Reset();
        USkeletalMeshComponent::ComputeSkinnedPositions(Component, Positions, Matrices, Lod, *Skin);
        if (Positions.Num() != NumVertices || !NumVertices)
        {
            return 12;
        }
        PositionFile->Serialize(Positions.GetData(), NumVertices * sizeof(FVector3f));
        if (Row <= 3 || Row % 250 == 0 || Row == 19)
        {
            UE_LOG(LogTemp, Display, TEXT("FACEBENCH row %d jaw %s, v0 %s"), Row,
                   *Component->GetBoneLocation(TEXT("FACIAL_C_Jaw"), EBoneSpaces::ComponentSpace).ToString(),
                   *Positions[0].ToString());
        }
    }
    UE_LOG(LogTemp, Display, TEXT("FACEBENCH %d samples in %.4f seconds"), Rows.Num() - 1,
           FPlatformTime::Seconds() - Start);
    PositionFile->Close();
#if PLATFORM_WINDOWS
    FString Channel;
    if (FParse::Value(*Params, TEXT("LiveChannel="), Channel))
    {
        FLiveChannel Link;
        int32 Pid = 0;
        if (!FParse::Value(*Params, TEXT("LiveOwner="), Pid) || Mapping.RawToControl.Num() > WeightStride ||
            !Link.Open(Channel, Pid, NumVertices))
        {
            return 14;
        }
        auto* Header = Link.Header;
        auto* Weights = reinterpret_cast<float*>(Header + HeaderWords);
        auto* OutputVertices = reinterpret_cast<FVector3f*>(Weights + WeightStride * LiveSlots);
        FLiveSkin Fast;
        bool bFast = Fast.Init(Lod, *Skin);
        float Error = 0.f;
        if (bFast)
        {
            Fast.Apply(Matrices, OutputVertices);
            for (int32 i = 0; i < NumVertices; i++)
            {
                Error = FMath::Max(Error, (OutputVertices[i] - Positions[i]).Size());
            }
            bFast = Error < 0.0001f;
        }
        Header[ELiveHeader::Ready] = 1;
        Header[ELiveHeader::VertexCount] = NumVertices;
        Header[ELiveHeader::RawCount] = Mapping.RawToControl.Num();
        Header[ELiveHeader::CachedSkin] = bFast ? 1 : 0;
        UE_LOG(LogTemp, Display, TEXT("FACEBENCH live ready, cached skin %d diff %.9f cm"), (int)bFast,
               Error);
        ::SetEvent(Link.Response);
        void* Handles[] = {Link.Client, Link.Request};
        int32 Batches = 0;
        while (!IsEngineExitRequested())
        {
            const auto Which = ::WaitForMultipleObjects(2, Handles, 0, 1000);
            if (Which == WAIT_TIMEOUT)
            {
                continue;
            }
            if (Which != WAIT_OBJECT_0 + 1 || Header[ELiveHeader::RequestMask] == 0)
            {
                break;
            }
            for (int32 Slot = 0; Slot < LiveSlots; ++Slot)
            {
                if (!(Header[ELiveHeader::RequestMask] & (1 << Slot)))
                {
                    continue;
                }
                Mapping.Apply(*Anim, Slot == 0, Weights + WeightStride * Slot);
                EvaluatePose();
                Matrices.Reset();
                Component->GetCurrentRefToLocalMatrices(Matrices, 0);
                if (bFast)
                {
                    Fast.Apply(Matrices, OutputVertices + NumVertices * Slot);
                }
                else
                {
                    USkeletalMeshComponent::ComputeSkinnedPositions(Component, Positions, Matrices, Lod,
                                                                    *Skin);
                    FMemory::Memcpy(OutputVertices + NumVertices * Slot, Positions.GetData(),
                                    NumVertices * sizeof(FVector3f));
                }
            }
            ++Batches;
            Header[ELiveHeader::ResponseId] = Header[ELiveHeader::RequestId];
            ::SetEvent(Link.Response);
            if (Batches % 120 == 0)
            {
                FTaskGraphInterface::Get().ProcessThreadUntilIdle(ENamedThreads::GameThread);
            }
        }
        UE_LOG(LogTemp, Display, TEXT("FACEBENCH live closed after %d batches"), Batches);
    }
#endif
    Component->UnregisterComponent();
    return PositionFile->IsError() ? 13 : 0;
}
