"""Offscreen study viewer. Inputs are UE/RigLogic-evaluated positions in centimeters."""

import cv2
import moderngl
import numba
import numpy as np


@numba.njit(cache=True)
def surface(x, t, material, n):
    out = np.zeros((n, 7), np.float32)
    out[:, :3] = x[:n]
    out[:, 6] = material
    for i, j, k in t:
        ux, uy, uz = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1], x[j, 2] - x[i, 2]
        vx, vy, vz = x[k, 0] - x[i, 0], x[k, 1] - x[i, 1], x[k, 2] - x[i, 2]
        a, b, c = uz * vy - uy * vz, ux * vz - uz * vx, uy * vx - ux * vy
        for r in (i, j, k):
            out[r, 3] += a
            out[r, 4] += b
            out[r, 5] += c
    return out


VS = """#version 330
in vec3 point; in vec3 norm_l; in float slot;
uniform mat3 R; uniform float aspect;
out vec3 normal; out vec3 pos; out vec3 global_pos;flat out float material;
void main(){
 vec3 v=R*(point-vec3(0.,5.8,159.9));
 normal=normalize(R*norm_l);material=slot;
 pos=v; global_pos=point;
 float f=1.+v.x/108.;
 gl_Position=vec4(v.y/((14.35)*aspect),v.z/14.35,v.x/40.,f);
}"""
FS = """#version 330
in vec3 normal;in vec3 pos;in vec3 global_pos;
flat in float material;
uniform vec3 eyeL;uniform vec3 eyeR;
layout(location=0) out vec4 base;
void main(){
 vec3 n=normalize(normal),v=normalize(vec3(-108.,0.,0.)-pos);
 vec3 key=normalize(vec3(-.85,-.7,1.15));
 vec3 fill=normalize(vec3(-.45,1.,.35));
 vec3 rim=normalize(vec3(.55,.6,.65));
 float l=max(.0,(dot(n,key)+.16)/1.16);
 float r=max(.0,dot(n,fill));
 float edge=pow(max(.0,dot(n,rim)),2.);
 float f=1.-max(0.,dot(n,v));
 vec3 col=vec3(.178,.195,.22)*(.86+.26*n.z)+l*vec3(.56,.556,.54)+r*vec3(.128,.15,.177);
 col+=vec3(.37,.445,.54)*edge+.1*pow(f,4.);
 float highlight=pow(max(0.,dot(n,normalize(key+v))),22.);
 col+=.045*highlight;
 if(material>0.5 && material<1.5) col=col*.69;
 if(material>2.5){
  float radius=distance(material<3.5?eyeL:eyeR,global_pos);
  float border=1.-smoothstep(.602,.63,radius);
  vec3 iris=vec3(.083,.122,.15)*(.7+.48*l+.25*r);
  iris*=1.-.7*smoothstep(.48,.60,radius);
  iris=mix(vec3(.009,.012,.022),iris,smoothstep(.215,.24,radius));
  col=mix(col*.95+.08,iris,border);
  col+=vec3(.85)*pow(max(0.,dot(n,normalize(v+key*.66))),240.);
 }
 base=vec4(col, pos.x);
}"""
V2 = """#version 330
out vec2 uv;
void main(){
 uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
 gl_Position=vec4(uv*2.-1.,0.,1.);
}"""
F2 = """#version 330
uniform sampler2D c;
in vec2 uv;out vec4 frag;
void main(){
 vec4 raw=texture(c,uv);
 vec3 bg=mix(vec3(.084,.109,.14),vec3(.165,.205,.248),.54*uv.y+.46*exp(-5.*dot(uv-.5,uv-.5)));
 if(raw.a>36.){frag=vec4(bg,1.);return;}
 float dz=0.;
 vec2 texel=1./vec2(textureSize(c,0));
 for(int i=0;i<18;i++){
   float a=2.399963*float(i);
   float dist=1.9+pow((float(i)+1.)/18.,1.5)*24.;
   vec2 off=dist*vec2(cos(a),sin(a))*texel;
   float p=texture(c,uv+off).a;float q=texture(c,uv-off).a;
   float m=raw.a;
   float th=.64*dist*texel.y*28.;
   float a1=m-p;float a2=m-q;
   float k=th*1.4+.065;
   dz+=(clamp((a1-.015)/k,-1.,1.)*(1.-smoothstep(.6,3.,abs(a1)))+
        clamp((a2-.015)/k,-1.,1.)*(1.-smoothstep(.6,3.,abs(a2))));
 }
 float ao=exp(-3.2*max(0.,dz/36.));
 vec3 rgb=pow(max(vec3(0.),raw.rgb*ao),vec3(.48));
 rgb=mix(bg,rgb,smoothstep(.002,.126,uv.y));
 frag=vec4(rgb,1.);
}"""


class Renderer:
    def __init__(self, rest, t, s, w=384, h=440, ss=2):
        self.w = w
        self.h = h
        self.size = (w * ss, h * ss)
        self.ctx = c = moderngl.create_standalone_context()
        self.p = c.program(vertex_shader=VS, fragment_shader=FS)
        self.p["aspect"].value = w / h
        self.n = int(s[5, 3])
        self.m = np.zeros(self.n, "f4")
        ts = []
        for mat, b, num, i, n in s[:5]:
            if mat in (0, 1, 3, 4):
                ts.append(t[b // 3 : b // 3 + num])
            self.m[i : i + n] = mat
        self.f = np.ascontiguousarray(np.vstack(ts), np.int32)
        self.iris = []
        for j in (3, 4):
            # Average the most anterior points to stabilize the iris center.
            vi = np.arange(s[j, 3], s[j, 3] + s[j, 4])
            self.iris.append(vi[np.argsort(rest[vi, 1])[-7:]])
        self.vbo = c.buffer(reserve=self.n * 7 * 4)
        self.ibo = c.buffer(self.f.tobytes())
        self.vao = c.vertex_array(self.p, [(self.vbo, "3f 3f 1f", "point", "norm_l", "slot")], self.ibo)
        self.texture = c.texture(self.size, 4, dtype="f2")
        self.texture.repeat_x = self.texture.repeat_y = False
        self.depth = c.depth_renderbuffer(self.size)
        self.target = c.framebuffer([self.texture], self.depth)
        self.post = c.program(vertex_shader=V2, fragment_shader=F2)
        self.rect = c.vertex_array(self.post, [])
        self.final = c.simple_framebuffer(self.size, components=3)

    def frame(self, x, R):
        c = self.ctx
        self.p["R"].write(np.asarray(R.T, dtype="f4").tobytes())
        for k, v in zip(("eyeL", "eyeR"), self.iris, strict=True):
            self.p[k].value = tuple(x[v].mean(0))
        self.vbo.write(surface(x, self.f, self.m, self.n).tobytes())
        c.enable(moderngl.DEPTH_TEST)
        self.target.use()
        self.target.clear(0.0, 0.0, 0.0, 64.0, depth=1.0)
        self.vao.render()
        self.final.use()
        c.disable(moderngl.DEPTH_TEST)
        self.texture.use(0)
        self.rect.render(vertices=3)
        arr = np.frombuffer(self.final.read(components=3, alignment=1), np.uint8).reshape(
            self.size[1], self.size[0], 3
        )
        return cv2.resize(arr, (self.w, self.h), interpolation=cv2.INTER_AREA)[::-1, :, ::-1].copy()
