#pragma once
#include "Animation/AnimInstance.h"
#include "Commandlets/Commandlet.h"
#include "FaceBench.generated.h"

/** Receives named raw controls before the normal MetaHuman post-process runs. */
UCLASS(Transient)
class FACEBENCH_API UFaceBenchAnim : public UAnimInstance
{
    GENERATED_BODY()
public:
    TArray<FName> Keys;
    TArray<float> Weights;
protected:
    virtual FAnimInstanceProxy* CreateAnimInstanceProxy() override;
    virtual void DestroyAnimInstanceProxy(FAnimInstanceProxy*) override;
};

/** Evaluate a pose CSV, then optionally serve the real-time shared-memory channel. */
UCLASS()
class FACEBENCH_API UFaceBenchCommandlet : public UCommandlet
{
    GENERATED_BODY()
public:
    virtual int32 Main(const FString& Params) override;
};
