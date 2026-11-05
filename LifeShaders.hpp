#pragma once
#include <string>
namespace life::shaders {
inline const std::string common = R"GLSL(#version 430 core
layout(local_size_x=128) in;
struct Agent {vec4 p;vec4 d;};
layout(std430,binding=0) buffer Agents {Agent agents[];};
layout(std430,binding=1) buffer Deposits {uvec2 deposits[];};
layout(std430,binding=2) buffer Environment {vec4 environment[];};
struct Metric {vec4 chemical;vec4 population;vec4 center;vec4 ranges;};
layout(std430,binding=3) buffer Metrics {Metric metrics[];};
layout(binding=0) uniform sampler3D field;
layout(rgba32f,binding=0) uniform image3D currentImage;
layout(rgba32f,binding=1) writeonly uniform image3D nextImage;
uniform int n,count,scene,frame,brushMode,brushOn;
uniform float dt,sensorDistance,decay,diffusion,speed,repulsion,brushRadius;
uniform vec3 brushPosition;
int cells(){return n*n*n;}
ivec3 cell(int i){return ivec3(i%n,(i/n)%n,i/(n*n));}
int index(ivec3 p){p=(p+ivec3(n))%n;return p.x+n*(p.y+n*p.z);}
int at(vec3 p){return index(ivec3(floor(fract(p)*float(n))));}
uint hash(uint x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}
float random(inout uint s){s=hash(s+0x9e3779b9u);return float(s>>8)*(1./16777216.);}
vec3 direction(inout uint s){float z=2.*random(s)-1.,a=6.28318530718*random(s);return vec3(sqrt(max(0.,1.-z*z))*vec2(cos(a),sin(a)),z);}
vec3 periodicDelta(vec3 a,vec3 b){vec3 d=a-b;return d-round(d);}
bool wall(vec3 p){return environment[at(p)].y>.5;}
bool bad(vec3 v){return any(isnan(v))||any(isinf(v));}
)GLSL";
inline const std::string resetField = R"GLSL(
void main(){int id=int(gl_GlobalInvocationID.x);if(id>=cells())return;ivec3 c=cell(id);vec3 p=(vec3(c)+.5)/float(n);
    float source=0.,solid=0.;
    if(scene>=2){for(int axis=0;axis<3;++axis)for(int side=0;side<2;++side){vec3 q=vec3(.5);q[axis]=side==0?.24:.76;vec3 d=periodicDelta(p,q);source=max(source,exp(-dot(d,d)/.002));}}
    if(scene==3){
        for(int axis=0;axis<3;++axis){vec3 q=p-.5;float a=q[(axis+1)%3],b=q[(axis+2)%3];
            if(abs(q[axis])<.018&&length(vec2(a,b)-vec2(.16*(axis==1?-1.:1.),0))>.115)solid=1.;}
    }
    if(solid>.5)source=0.;environment[id]=vec4(source,solid,0,0);deposits[id]=uvec2(0);
    vec4 value=vec4(0,0,3.*source,solid);imageStore(currentImage,c,value);imageStore(nextImage,c,value);
}
)GLSL";
inline const std::string resetAgents = R"GLSL(
void main(){uint id=gl_GlobalInvocationID.x;if(id>=uint(count))return;uint seed=hash(id+1729u);float species=scene==1?float(id%2u):0.;
    vec3 p=vec3(.5);for(int trial=0;trial<64;++trial){
        if(scene==1)p=vec3(.35+.30*species,.5,.4+.2*species)+direction(seed)*(.23*pow(random(seed),1./3.));
        else if(scene==3)p=vec3(random(seed),random(seed),random(seed));
        else p=vec3(.5)+direction(seed)*(.32*pow(random(seed),1./3.));
        p=fract(p);if(!wall(p))break;
    }
    agents[id].p=vec4(p,species);agents[id].d=vec4(direction(seed),0);
}
)GLSL";
inline const std::string clear = R"GLSL(
void main(){uint id=gl_GlobalInvocationID.x;if(id<uint(cells()))deposits[id]=uvec2(0);}
)GLSL";
inline const std::string paint = R"GLSL(
void main(){int id=int(gl_GlobalInvocationID.x);if(id>=cells()||brushOn==0)return;ivec3 c=cell(id);vec3 p=(vec3(c)+.5)/float(n);
    if(length(periodicDelta(p,brushPosition))>brushRadius)return;
    vec4 e=environment[id],v=imageLoad(currentImage,c);
    if(brushMode==0){e=vec4(1,0,0,0);v.z=max(v.z,2.);v.w=0.;}
    if(brushMode==1){e=vec4(0,1,0,0);v=vec4(0,0,0,1);}
    if(brushMode==2){e=vec4(0);v=vec4(0);}
    environment[id]=e;imageStore(currentImage,c,v);
}
)GLSL";
inline const std::string move = R"GLSL(
float sense(vec3 p,int species){if(wall(p))return -1e6;vec3 f=textureLod(field,fract(p),0).xyz;
    return f[species]-repulsion*f[1-species]+2.*f.z;}
bool blockedMove(vec3 p,vec3 delta){
    // The supported step is shorter than a voxel: at most one crossing per axis.
    // Traverse crossed cells so a diagonal cannot skip a thin solid corner.
    ivec3 c=ivec3(floor(p*float(n))),advance=ivec3(sign(delta));
    vec3 spacing=1./max(abs(delta)*float(n),vec3(1e-20));
    vec3 edge=(vec3(c)+step(vec3(0),delta))/float(n);
    vec3 nextT=(edge-p)/vec3(abs(delta.x)<1e-20?1e-20:delta.x,abs(delta.y)<1e-20?1e-20:delta.y,abs(delta.z)<1e-20?1e-20:delta.z);
    for(int a=0;a<3;++a)if(advance[a]==0)nextT[a]=1e30;
    for(int k=0;k<4;++k){int axis=nextT.x<=nextT.y&&nextT.x<=nextT.z?0:(nextT.y<=nextT.z?1:2);
        if(nextT[axis]>1.)break;c[axis]+=advance[axis];if(environment[index(c)].y>.5)return true;nextT[axis]+=spacing[axis];}
    return wall(p);
}
void main(){uint id=gl_GlobalInvocationID.x;if(id>=uint(count))return;Agent a=agents[id];
    uint seed=hash(id+uint(frame)*747796405u+2891336453u);vec3 p=a.p.xyz,d=a.d.xyz;
    // Painting can enclose an agent. Relocate it deterministically to a free voxel.
    if(wall(p)){for(int trial=0;trial<128;++trial){vec3 candidate=vec3(random(seed),random(seed),random(seed));if(!wall(candidate)){p=candidate;d=direction(seed);break;}}}
    int species=int(a.p.w);vec3 u=normalize(cross(d,abs(d.y)<.9?vec3(0,1,0):vec3(1,0,0))),v=cross(d,u);
    vec3 best=d;float bestScore=sense(p+d*sensorDistance,species);
    for(int k=0;k<8;++k){float angle=6.28318530718*float(k)/8.;vec3 candidate=normalize(d*.7960838+(u*cos(angle)+v*sin(angle))*.6051864);
        float score=sense(p+candidate*sensorDistance,species);if(score>bestScore+1e-6){bestScore=score;best=candidate;}}
    d=normalize(mix(d,best,min(1.,12.*dt)) + direction(seed)*.035);
    vec3 next=fract(p+d*(speed*dt));
    if(blockedMove(p,d*(speed*dt)))d=normalize(-d+direction(seed)*.3);
    else p=next;
    agents[id].p=vec4(p,a.p.w);agents[id].d=vec4(d,a.d.w+dt);
    if(!wall(p)){int i=at(p);if(species==0)atomicAdd(deposits[i].x,1u);else atomicAdd(deposits[i].y,1u);}
}
)GLSL";
inline const std::string diffuse = R"GLSL(
void main(){int id=int(gl_GlobalInvocationID.x);if(id>=cells())return;ivec3 c=cell(id);vec4 e=environment[id];
    if(e.y>.5){imageStore(nextImage,c,vec4(0,0,0,1));return;}
    vec3 f=texelFetch(field,c,0).xyz,lap=vec3(0);
    for(int axis=0;axis<3;++axis)for(int side=-1;side<=1;side+=2){ivec3 q=c;q[axis]+=side;q=(q+ivec3(n))%n;
        if(environment[index(q)].y<.5)lap+=texelFetch(field,q,0).xyz-f;}
    vec3 result=f+lap*vec3(diffusion,diffusion,.0007)*(dt*float(n*n));
    result.xy*=exp(-decay*dt);
    float normalization=float(cells())/float(max(count,1));
    result.xy+=vec2(deposits[id])*(.20*dt*normalization);
    result.z=max(0.,result.z-.045*dt*normalization*float(deposits[id].x+deposits[id].y));
    result.z+=dt*1.5*e.x*(3.-result.z);
    imageStore(nextImage,c,vec4(max(result,vec3(0)),0));
}
)GLSL";
inline const std::string reduce = R"GLSL(
shared vec4 chemical[128],population[128],center[128],ranges[128];
void main(){uint id=gl_GlobalInvocationID.x,k=gl_LocalInvocationID.x;
    chemical[k]=vec4(0);population[k]=vec4(0);center[k]=vec4(0);ranges[k]=vec4(1e30,0,0,0);
    if(id<uint(cells())){vec4 f=texelFetch(field,cell(int(id)),0);bool invalid=bad(f.xyz)||isnan(f.w)||isinf(f.w);
        if(invalid)population[k].z+=1.;else{chemical[k]=vec4(f.xyz,environment[id].y>.5?1.:0.);ranges[k].xy=vec2(min(f.x,min(f.y,f.z)),max(f.x,max(f.y,f.z)));}
        ranges[k].w=float(deposits[id].x+deposits[id].y);
    }
    if(id<uint(count)){Agent a=agents[id];bool invalid=bad(a.p.xyz)||bad(a.d.xyz)||any(lessThan(a.p.xyz,vec3(0)))||any(greaterThanEqual(a.p.xyz,vec3(1)))||!(a.p.w==0.||a.p.w==1.);
        if(invalid)population[k].z+=1.;else{population[k][int(a.p.w)]+=1.;population[k].w+=wall(a.p.xyz)?1.:0.;center[k]=vec4(a.p.xyz,dot(a.p.xyz-.5,a.p.xyz-.5));ranges[k].z=abs(length(a.d.xyz)-1.);}}
    barrier();for(uint s=64;s>0;s>>=1){if(k<s){chemical[k]+=chemical[k+s];population[k]+=population[k+s];center[k]+=center[k+s];
        ranges[k]=vec4(min(ranges[k].x,ranges[k+s].x),max(ranges[k].yz,ranges[k+s].yz),ranges[k].w+ranges[k+s].w);}barrier();}
    if(k==0){uint o=gl_WorkGroupID.x+1;metrics[o].chemical=chemical[0];metrics[o].population=population[0];metrics[o].center=center[0];metrics[o].ranges=ranges[0];}
}
)GLSL";
inline const std::string finalReduce = R"GLSL(
void main(){if(gl_GlobalInvocationID.x!=0)return;Metric m;m.chemical=vec4(0);m.population=vec4(0);m.center=vec4(0);m.ranges=vec4(1e30,0,0,0);
    for(int i=1;i<=(max(cells(),count)+127)/128;++i){m.chemical+=metrics[i].chemical;m.population+=metrics[i].population;m.center+=metrics[i].center;
        m.ranges=vec4(min(m.ranges.x,metrics[i].ranges.x),max(m.ranges.yz,metrics[i].ranges.yz),m.ranges.w+metrics[i].ranges.w);}
    metrics[0]=m;}
)GLSL";
inline const std::string fullscreen = R"GLSL(#version 430 core
out vec2 uv;void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);uv=p;gl_Position=vec4(p*2.-1.,0,1);}
)GLSL";
inline const std::string volume = R"GLSL(#version 430 core
layout(binding=0) uniform sampler3D field;
uniform vec3 eye,forward,right,up;
uniform float aspect,opacity,cut;
uniform int viewMode;
in vec2 uv;out vec4 color;
vec3 background=vec3(.012,.018,.030);
vec3 emission(vec4 f){vec3 c=vec3(.12,.95,.72)*f.x+vec3(1.,.22,.46)*f.y+vec3(1.,.74,.16)*f.z*.35+vec3(.35,.43,.52)*f.w*5.;return c;}
void main(){
    vec3 ray=normalize(forward+right*((uv.x*2.-1.)*aspect*tan(.325))+up*((uv.y*2.-1.)*tan(.325)));
    vec3 safe=vec3(abs(ray.x)<1e-7?1e-7:ray.x,abs(ray.y)<1e-7?1e-7:ray.y,abs(ray.z)<1e-7?1e-7:ray.z);
    vec3 lo=(vec3(-.5)-eye)/safe,hi=(vec3(.5)-eye)/safe;vec3 nearT=min(lo,hi),farT=max(lo,hi);
    float entry=max(0.,max(nearT.x,max(nearT.y,nearT.z))),exitT=min(farT.x,min(farT.y,farT.z));
    if(exitT<=entry){color=vec4(background,1);return;}
    if(viewMode>=3){int axis=viewMode==3?2:(viewMode==4?1:0);float t=(cut-.5-eye[axis])/safe[axis];
        if(t<entry||t>exitT){color=vec4(background,1);return;}
        vec4 f=texture(field,clamp(eye+ray*t+.5,0.,1.));
        vec3 chemicals=vec3(1)-exp(-emission(vec4(f.xyz,0))*opacity*.5);
        color=vec4(mix(chemicals,vec3(.20,.27,.34),clamp(f.w,0.,1.)),1);return;}
    if(viewMode==2){color=vec4(background,1);return;}
    const int samples=144;float step=(exitT-entry)/float(samples);vec3 accum=vec3(0);float transmission=1.;
    for(int i=0;i<samples;++i){vec3 p=eye+ray*(entry+(float(i)+.5)*step)+.5;if(p.z>cut)continue;
        vec4 f=max(texture(field,p),vec4(0));float density=f.x+f.y+.35*f.z+5.*f.w;
        float alpha=1.-exp(-density*opacity*step);vec3 tint=emission(f)/max(density,1e-6);
        accum+=transmission*alpha*tint;transmission*=1.-alpha;if(transmission<.008)break;}
    color=vec4(accum+background*transmission,1);
}
)GLSL";
inline const std::string agentVertex = R"GLSL(#version 430 core
layout(location=0) in vec4 position;layout(location=1) in vec4 heading;
uniform mat4 view,projection;uniform float cut;uniform int viewMode;
out vec3 tint;
void main(){vec3 p=position.xyz-.5;gl_Position=projection*view*vec4(p,1);gl_PointSize=1.8;
    tint=position.w<.5?vec3(.24,1.,.78):vec3(1.,.32,.52);
    if(position.z>cut)gl_Position=vec4(2,2,2,1);
}
)GLSL";
inline const std::string agentFragment = R"GLSL(#version 430 core
in vec3 tint;out vec4 color;void main(){vec2 d=gl_PointCoord*2.-1.;float q=dot(d,d);if(q>1.)discard;color=vec4(tint,.55*(1.-q));}
)GLSL";
inline const std::string boxVertex = R"GLSL(#version 430 core
uniform mat4 view,projection;uniform vec3 brushPosition;uniform float brushRadius;uniform int brushOn;
out vec4 tint;
void main(){int i=gl_VertexID;vec3 p;
    if(i<24){int axis=i/8,edge=(i%8)/2,endpoint=i%2;p=vec3(-.5);p[axis]=float(endpoint)-.5;p[(axis+1)%3]=float(edge%2)-.5;p[(axis+2)%3]=float(edge/2)-.5;tint=vec4(.23,.40,.52,.55);}
    else {int axis=(i-24)/2;p=brushPosition-.5;p[axis]+=((i%2)==0?-1.:1.)*brushRadius;tint=vec4(1.,.85,.25,brushOn!=0?1.:0.);}
    gl_Position=projection*view*vec4(p,1);
}
)GLSL";
inline const std::string boxFragment = R"GLSL(#version 430 core
in vec4 tint;out vec4 color;void main(){color=tint;}
)GLSL";
} // namespace life::shaders
