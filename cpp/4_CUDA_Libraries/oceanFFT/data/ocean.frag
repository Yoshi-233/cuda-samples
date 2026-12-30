// GLSL fragment shader
// 对照 ocean.vert 的三个同名输出。这里拿到的是三角形内部经透视校正插值的值，每个片元再单独算颜色。
varying vec3 eyeSpacePos;
varying vec3 worldSpaceNormal;
varying vec3 eyeSpaceNormal;

uniform vec4 deepColor;
uniform vec4 shallowColor;
uniform vec4 skyColor;
uniform vec3 lightDir;

void main()
{
    // eyeSpacePos 从相机指向片元。下面点乘用负号，得到从海面指向相机的方向。
    vec3 eyeVector              = normalize(eyeSpacePos);
    // 顶点处的单位向量经过插值后长度可能变化，使用前在片元处重新归一化。
    vec3 eyeSpaceNormalVector   = normalize(eyeSpaceNormal);
    vec3 worldSpaceNormalVector = normalize(worldSpaceNormal);

    // 正对海面时 facing 接近 1，掠射时接近 0。视线和法线都用观察空间坐标。
    float facing    = max(0.0, dot(eyeSpaceNormalVector, -eyeVector));
    // 五次幂是简化的菲涅耳项。掠射时天空颜色更明显，背向时上方 max 已将 facing 限为 0。
    float fresnel   = pow(1.0 - facing, 5.0); // Fresnel approximation
    // 光照方向来自 display 的 (0,1,0)，所以漫反射强度直接取世界法线 y 的非负部分。
    float diffuse   = max(0.0, dot(worldSpaceNormalVector, lightDir));
    
//    vec4 waterColor = mix(shallowColor, deepColor, facing);
    // 上面的浅水、深水混合已被注释掉。当前程序固定使用 deepColor=(0,0.1,0.4,1)。
    vec4 waterColor = deepColor;
    
//    gl_FragColor = gl_Color;
//    gl_FragColor = vec4(fresnel);
//    gl_FragColor = vec4(diffuse);
//    gl_FragColor = waterColor;
//    gl_FragColor = waterColor*diffuse;
    // 在 512 × 512 的首帧，取左下角为原点的像素 (258,256)。它由 33152、32897、33153 三顶点组成的三角形覆盖。
    // 由顶点位置反算的透视校正权重约为 (0.06715,0.78533,0.14753)，插值、归一化后 diffuse≈0.48631。
    // facing≈0.78530，fresnel≈0.000456，skyColor 为白色。算出的 RGB 乘 255 约为 (0.12,12.52,49.72)，
    // 与本次 T400 离屏读回的 (0,13,50) 对得上。一个顶点会影响多个片元，不能直接按顶点号查屏幕像素。
    gl_FragColor = waterColor*diffuse + skyColor*fresnel;
}