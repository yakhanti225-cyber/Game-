// UNTESTED in Unreal. Body of a Material "Custom" node (output type: CMOT Float3 = BaseColor).
// Inputs : Base(float3), Rough, Metal, Cavity(Mask.g), FX(float4: T_FF_FXMask), WorldUp(N.z), ObjLow(0 top..1 bottom),
//          Wet, Mud, Dust, Snow, Burn, Blood, Age
// Extra outputs (float1): OutRough, OutMetal
float low  = 1 - smoothstep(0.35, 0.62, Cavity);
float3 col = Base; float r = Rough; float m = Metal; float k;

if (Age > 0) {                                   // settles in cavities
    k = saturate(Age * (low * 1.5 + (FX.a - 0.5) * 2.2 + (FX.r - 0.5)));
    float3 grime = lerp(float3(0.035,0.025,0.015), float3(0.16,0.055,0.015), step(0.5, m));
    col = lerp(col, grime * (0.5 + FX.r), k * 0.85); r = lerp(r, 0.85, k); m *= 1 - k * 0.85;
}
k = smoothstep(0.0, 0.25, Mud * 1.5 + ObjLow * 0.55 - 0.75 + low * 0.45 + FX.r * 0.8 - 0.25) * step(0.001, Mud);
col = lerp(col, float3(0.075,0.043,0.02) * (0.6 + FX.a), k); r = lerp(r, 0.62, k); m *= 1 - k;
k = smoothstep(1 - Burn, 1.12 - Burn, FX.a * 0.7 + FX.r * 0.3) * step(0.001, Burn);
col = lerp(col, float3(0.006,0.005,0.004), k); r = lerp(r, 0.93, k); m *= 1 - k * 0.7;
k = smoothstep(1 - Blood, 1.08 - Blood, FX.g * 0.75 + FX.r * 0.25) * step(0.001, Blood);
col = lerp(col, float3(0.085,0.003,0.002), k * 0.92); r = lerp(r, 0.18, k); m *= 1 - k;
k = saturate(Dust * (smoothstep(-0.1, 0.9, WorldUp) * 0.8 + low * 0.7) * (0.5 + FX.r));
col = lerp(col, float3(0.33,0.27,0.19), k * 0.8); r = lerp(r, 0.95, k); m *= 1 - k * 0.85;
if (Wet > 0) {
    float pool = smoothstep(0.0, 0.4, Wet * 1.3 + low * 0.6 - 0.75);
    col *= lerp(1.0, lerp(0.5, 0.85, m), Wet); r = lerp(r, 0.06, saturate(Wet * 0.75 + pool));
}
k = smoothstep(0.0, 0.12, WorldUp * 1.1 + FX.r * 0.5 + low * 0.2 - 1.35 + Snow * 1.5) * step(0.001, Snow);
col = lerp(col, float3(0.76,0.81,0.87), k); r = lerp(r, 0.72, k); m *= 1 - k;

OutRough = r; OutMetal = m;
return col;
