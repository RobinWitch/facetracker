// Match Epic's destination-to-source bilinear sampler and its byte rounding.
ByteAddressBuffer image : register(t0);
RWByteAddressBuffer tensor : register(u0);
cbuffer Parameters : register(b0) {
    uint width, height, outputWidth, outputHeight;
    float m0, m1, m2, m3;
    float m4, m5, gain, bias;
    uint originX, originY, rowPixels;
};

uint packedBgr(uint2 pixel) {
    uint address = 3 * (pixel.x - originX + (pixel.y - originY) * rowPixels);
    uint2 words = image.Load2(address & ~3u);
    uint shift = (address & 3u) * 8;
    return shift == 0 ? words.x : (words.x >> shift) | (words.y << (32 - shift));
}

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= outputWidth || id.y >= outputHeight) return;
    precise float x = (m0 * id.x + m1 * id.y) + m2;
    precise float y = (m3 * id.x + m4 * id.y) + m5;
    uint index = id.x + id.y * outputWidth, plane = outputWidth * outputHeight;
    if (!(x >= 0 && x <= float(width-1) && y >= 0 && y <= float(height-1))) {
        [unroll] for (uint c=0; c<3; ++c) tensor.Store(4*(index+c*plane), asuint(bias));
        return;
    }
    uint2 lo = uint2(x,y);
    uint2 hi = lo + uint2(x > float(lo.x), y > float(lo.y));
    precise float lx = float(hi.x) - x, ty = float(hi.y) - y;
    precise float tl = lx*ty, tr = (1-lx)*ty, bl = lx*(1-ty), br = (1-lx)*(1-ty);
    uint a = packedBgr(lo), b = packedBgr(uint2(hi.x,lo.y));
    uint c = packedBgr(uint2(lo.x,hi.y)), d = packedBgr(hi);
    [unroll] for (uint channel=0; channel<3; ++channel) {
        uint shift = channel*8;
        precise float sample = ((tl*((a>>shift)&255) + tr*((b>>shift)&255)) +
                                 bl*((c>>shift)&255)) + br*((d>>shift)&255);
        precise float value = floor(sample)*gain + bias;
        tensor.Store(4*(index+(2-channel)*plane), asuint(value));
    }
}
