using UnrealBuildTool;
public class FaceBench : ModuleRules {
    public FaceBench(ReadOnlyTargetRules target) : base(target) {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new[] {"Core","CoreUObject","Engine"});
        PrivateDependencyModuleNames.AddRange(new[] {"UnrealEd","RenderCore","RHI"});
    }
}
