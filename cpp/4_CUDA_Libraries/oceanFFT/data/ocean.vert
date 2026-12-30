// GLSL vertex shader
// 来源见 oceanFFT.cpp 的 display。下面三个量由每个顶点写出，光栅化后插值交给 ocean.frag。
varying vec3 eyeSpacePos;
varying vec3 worldSpaceNormal;
varying vec3 eyeSpaceNormal;
// heightScale 同时缩放顶点高度和两条切线的竖直分量。当前代码没有使用 chopiness 产生水平位移。
uniform float heightScale; // = 0.5;
uniform float chopiness;   // = 1.0;
uniform vec2  size;        // = vec2(256.0, 256.0);

void main()
{
    // GL_TEXTURE0 和 GL_TEXTURE1 在这里提供两组逐顶点属性。每个索引取一个高度和一对高度差。
    // 例如编号 32897 读到 height≈0.01082786，slope≈(−0.01937230,−0.02205853)，无需采样纹理。
    float height     = gl_MultiTexCoord0.x;
    vec2  slope      = gl_MultiTexCoord1.xy;

    // 行号递增对应世界 Z，列号递增对应世界 X。两条切线分别是 (0, Δ行高×0.5, 2/256)、(2/256, Δ列高×0.5, 0)。
    // 按 Z 叉乘 X 得到朝上的法线。平地两项差值为 0 时结果是 (0,1,0)，交换叉乘顺序会反向。
    // 代入本例两个相等的尺寸，可化简成 normalize(vec3(−64×slope.x, 1, −64×slope.y))。
    // 更新高度时并未缩放差值。这里沿用着色器的跨度 2/256，顶点坐标中相邻两点间距为 2/255，
    // 差分则跨了左右两个间距。这个法线按示例比例强调了起伏，几何上做严格中心差分要考虑实际跨度。
    // calculate surface normal from slope for shading
	vec3 normal      = normalize(cross( vec3(0.0, slope.y*heightScale, 2.0 / size.x), vec3(2.0 / size.y, slope.x*heightScale, 0.0)));
    // 跟踪点在 t=0 的法线约为 (0.58251,0.46983,0.66328)。本例没有另施模型变换，可以直接用在世界空间。
    worldSpaceNormal = normal;

    // calculate position and transform to homogeneous clip space
    // 固定网格给出 x、z，动态高度决定 y，跟踪点约为 (0.011765,0.005414,0.003922)。w=1 表示位置。
    vec4 pos         = vec4(gl_Vertex.x, height * heightScale, gl_Vertex.z, 1.0);
    // 得到齐次裁剪坐标。之后经裁剪、透视除法、视口变换和光栅化产生片元。
    gl_Position      = gl_ModelViewProjectionMatrix * pos;
    
    // 观察空间中相机位于原点。片元用位置构造视线，用法线矩阵变换后的法线与之点乘。
    eyeSpacePos      = (gl_ModelViewMatrix * pos).xyz;
    eyeSpaceNormal   = (gl_NormalMatrix * normal).xyz;
}
