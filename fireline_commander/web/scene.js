"use strict";
/* A small WebGL scene: the organisers' real terrain with fire, fire lines, smoke and embers.
   Everything depends only on the time it is given, so the home page and the film show the same thing. No libraries. */
(function(){
const N=64,M=257,H=.60;
const rnd=i=>{const x=Math.sin(i*127.1+311.7)*43758.5453;return x-Math.floor(x)},clamp=(v,a=0,b=1)=>Math.min(b,Math.max(a,v)),sm=(a,b,x)=>{x=clamp((x-a)/(b-a));return x*x*(3-2*x)};
const mul=(a,b)=>{const o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)for(let k=0;k<4;k++)o[c*4+r]+=a[k*4+r]*b[c*4+k];return o};
const sub=(a,b)=>a.map((v,i)=>v-b[i]),dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],unit=a=>{const l=Math.hypot(...a)||1;return a.map(v=>v/l)};
function look(eye,at){const z=unit(sub(eye,at)),x=unit(cross([0,1,0],z)),y=cross(z,x);return new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(x,eye),-dot(y,eye),-dot(z,eye),1])}
function persp(f,a,n,r){const t=1/Math.tan(f/2);return new Float32Array([t/a,0,0,0,0,t,0,0,0,0,(r+n)/(n-r),-1,0,0,2*r*n/(n-r),0])}

const NOISE=`float h21(vec2 p){p=fract(p*vec2(123.34,456.21));p+=dot(p,p+45.32);return fract(p.x*p.y);}
float vn(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(h21(i),h21(i+vec2(1,0)),f.x),mix(h21(i+vec2(0,1)),h21(i+vec2(1,1)),f.x),f.y);}
float fbm(vec2 p){float a=.5,s=0.;for(int i=0;i<4;i++){s+=a*vn(p);p=p*2.03+17.;a*=.5;}return s;}`;
const VS=`#version 300 es
layout(location=0)in vec3 p;layout(location=1)in vec3 n;layout(location=2)in float hs;uniform mat4 vp;out float Hs;out vec3 P;out vec3 Nn;out vec2 uv;
void main(){P=p;Nn=n;Hs=hs;uv=vec2(p.x*.5+.5,-p.z*.5+.5);gl_Position=vp*vec4(p,1);}`;
const FS=`#version 300 es
precision highp float;in vec3 P;in vec3 Nn;in vec2 uv;in float Hs;out vec4 o;uniform sampler2D A,B;uniform float t,ghost,fog,lift;uniform vec3 eye,bg;${NOISE}
vec4 cub(sampler2D s,vec2 u){vec2 q=u*64.-.5,i=floor(q),f=fract(q);f=f*f*(3.-2.*f);return texture(s,(i+f+.5)/64.);}
void main(){
  vec2 w=uv+(vec2(fbm(uv*46.),fbm(uv*46.+9.))-.47)*.022;vec4 a=cub(A,w),b=cub(B,w);
  vec3 n=normalize(Nn),L=normalize(vec3(-.55,.62,-.42)),V=normalize(eye-P);float h=P.y/${H.toFixed(2)};
  float d=max(dot(n,L),0.),tex=fbm(uv*90.);
  vec3 low=vec3(.022,.058,.050),high=vec3(.120,.150,.140);vec3 c=mix(low,high,clamp(h*1.1,0.,1.))*(.22+1.75*d)*(.75+.5*tex);
  c+=vec3(.05,.10,.13)*pow(1.-max(dot(n,V),0.),3.)*.7;
  float k=Hs*13.,l=abs(fract(k-.5)-.5)/fwidth(k);c+=vec3(.16,.25,.25)*(1.-smoothstep(.2,1.5,l))*.55;
  c*=1.+lift;
  float burnt=a.g;c=mix(c,vec3(.016,.012,.011)*(1.+2.5*d)*(.6+tex),burnt*.88);
  float spark=step(.82,vn(uv*430.))*burnt*(.5+.5*sin(t*2.4+40.*vn(uv*80.)));c+=vec3(.75,.20,.04)*spark*.30*(1.-a.r);
  float fl=fbm(uv*70.+vec2(0,-t*1.1))*.75+fbm(uv*150.+vec2(t*.8,0))*.35;float f=smoothstep(.16,.72,a.r*(.58+.85*fl));
  vec3 hot=mix(vec3(.62,.10,.01),mix(vec3(.95,.36,.06),vec3(1.,.74,.36),smoothstep(.72,1.,f)),smoothstep(.1,.7,f));c=mix(c,hot,f*(1.-ghost));
  float g=textureLod(A,uv,2.2).r*.55+textureLod(A,uv,3.4).r*.8;c+=vec3(1.,.34,.07)*g*(.35+.9*max(dot(n,normalize(vec3(0,.7,.2))),0.))*.62*(.9+.1*sin(t*7.))*(1.-ghost*.6);
  float ln=smoothstep(.35,.75,a.b);c=mix(c,vec3(.33,.70,1.),ln*.92);c+=vec3(.10,.30,.55)*textureLod(A,uv,2.).b*.5;
  float p=b.r;vec2 cell=fract(uv*64.);float grid=smoothstep(.0,.10,min(cell.x,cell.y));float pf=smoothstep(.03,1.,p);c=mix(c,mix(vec3(.45,.17,.04),vec3(1.,.72,.40),pf)*(.55+.45*grid),clamp(p*1.25,0.,.92));
  float hz=b.g*fog;float st=smoothstep(.42,.5,abs(fract((uv.x+uv.y)*52.)-.5));c=mix(c,vec3(.085,.105,.110)*(.7+.5*tex)+vec3(.09)*st,hz*.86);
  float e=smoothstep(0.,.10,min(min(uv.x,1.-uv.x),min(uv.y,1.-uv.y))+.035*(fbm(uv*9.)-.5));float D=length(eye-P);c=mix(bg,c,e*(1.-smoothstep(3.0,5.6,D)*.8));o=vec4(c,1);}`;
const PV=`#version 300 es
layout(location=0)in vec4 p;layout(location=1)in vec4 k;uniform mat4 vp;uniform float px;out vec4 K;void main(){gl_Position=vp*vec4(p.xyz,1);gl_PointSize=min(p.w*px/gl_Position.w,400.);K=k;}`;
const PF=`#version 300 es
precision highp float;in vec4 K;out vec4 o;uniform float t;${NOISE}
void main(){vec2 q=gl_PointCoord*2.-1.;float r=length(q);
  if(K.x<.5){float a=exp(-r*r*5.)*K.y;o=vec4(vec3(1.,.55,.18)*a*1.6,a*.2);}
  else if(K.x<1.5){float y=1.-gl_PointCoord.y;float n=fbm(vec2(q.x*1.7+K.z*31.,gl_PointCoord.y*2.2+t*2.6+K.z*17.));float w=(1.-y)*(.62+.25*sin(K.z*40.));float a=smoothstep(w,w*.25,abs(q.x+(n-.47)*y*1.1))*smoothstep(1.,.45,y+n*.42)*smoothstep(0.,.12,y)*K.y;vec3 c=mix(vec3(1.,.80,.42),vec3(.95,.24,.03),smoothstep(.1,.75,y));o=vec4(c*a*.50,a*.42);}
  else{float n=fbm(q*1.6+K.z*50.+t*.07);float a=smoothstep(1.,.1,r+n*.45)*K.y;vec3 c=mix(vec3(.10,.115,.125),vec3(.62,.24,.07),K.w);o=vec4(c*a,a);}}`;

const TV=`#version 300 es
precision highp float;layout(location=0)in vec4 p;layout(location=1)in vec2 k;uniform mat4 vp;uniform float px;uniform sampler2D A;out vec4 K;
void main(){vec4 a=textureLod(A,vec2(p.x*.5+.5,-p.z*.5+.5),0.);float g=textureLod(A,vec2(p.x*.5+.5,-p.z*.5+.5),2.6).r;float s=p.w*(1.-.45*a.g);gl_Position=vp*vec4(p.x,p.y+s*.42,p.z,1);gl_PointSize=s*px/gl_Position.w;float e=min(1.-abs(p.x),1.-abs(p.z));K=vec4(k.x,a.g,g,smoothstep(.0,.16,e)*(1.-smoothstep(3.,5.,gl_Position.w)));}`;
const TF=`#version 300 es
precision highp float;in vec4 K;out vec4 o;uniform vec3 bg;void main(){vec2 q=gl_PointCoord;float w=.40*q.y;float x=abs(q.x-.5);if(x>w*(.78+.22*step(.5,fract(q.y*3.3)))||q.y>.98)discard;float l=.45+.9*smoothstep(.62,.30,q.x);
vec3 c=mix(vec3(.020,.062,.048),vec3(.050,.112,.080),K.x)*l;c=mix(c,vec3(.016,.013,.012)*l,K.y);c+=vec3(1.,.36,.08)*K.z*.55*l;o=vec4(mix(bg,c,K.w),1);}`;

class Scene{
  constructor(cv,elev,opt={}){
    this.cv=cv;const g=this.g=cv.getContext("webgl2",{antialias:true,alpha:false,preserveDrawingBuffer:!!opt.keep});if(!g)throw Error("no WebGL");
    this.bg=opt.bg||[.030,.041,.046];this.cam={az:.5,el:.62,dist:2.7,at:[0,.1,0],fov:.72};this.ghost=0;this.fog=0;this.lift=0;this.smoke=1;
    // smooth the 64 x 64 heights and resample them
    let e=Float32Array.from(elev,v=>v/200);for(let k=0;k<2;k++){const s=new Float32Array(N*N);for(let r=0;r<N;r++)for(let c=0;c<N;c++){let a=0,w=0;for(let i=-2;i<=2;i++)for(let j=-2;j<=2;j++){const y=clamp(r+i,0,63),x=clamp(c+j,0,63),q=Math.exp(-(i*i+j*j)/2.4);a+=e[y*N+x]*q;w+=q}s[r*N+c]=a/w}e=s}
    const lo=Math.min(...e),hi=Math.max(...e);this.e=e.map(v=>(v-lo)/(hi-lo));
    const vn=(x,y)=>{const i=Math.floor(x),j=Math.floor(y),f=sm(0,1,x-i),q=sm(0,1,y-j),R=(a,b)=>rnd(a*57+b*131+7);return (R(i,j)*(1-f)+R(i+1,j)*f)*(1-q)+(R(i,j+1)*(1-f)+R(i+1,j+1)*f)*q};
    this.grid=new Float32Array(M*M);for(let r=0;r<M;r++)for(let c=0;c<M;c++){const y=r/(M-1)*63,x=c/(M-1)*63;this.grid[r*M+c]=this.raw(y,x)*H+(vn(x*.34+3,y*.34)-.5)*.055+(vn(x*.9,y*.9)-.5)*.012}
    const v=new Float32Array(M*M*7),G=(r,c)=>this.grid[clamp(r,0,M-1)*M+clamp(c,0,M-1)],d=2/(M-1);
    for(let r=0;r<M;r++)for(let c=0;c<M;c++){const i=(r*M+c)*7,n=unit([-(G(r,c+1)-G(r,c-1))/(2*d),1,(G(r+1,c)-G(r-1,c))/(2*d)]);v.set([c*d-1,G(r,c),1-r*d,...n,this.raw(r/(M-1)*63,c/(M-1)*63)],i)}
    const ix=new Uint32Array((M-1)*(M-1)*6);let k=0;for(let r=0;r<M-1;r++)for(let c=0;c<M-1;c++){const a=r*M+c;ix.set([a,a+1,a+M,a+1,a+M+1,a+M],k);k+=6}this.count=k;
    const prog=(a,b)=>{const p=g.createProgram();for(const[s,x]of[[g.VERTEX_SHADER,a],[g.FRAGMENT_SHADER,b]]){const h=g.createShader(s);g.shaderSource(h,x);g.compileShader(h);if(!g.getShaderParameter(h,g.COMPILE_STATUS))throw Error(g.getShaderInfoLog(h));g.attachShader(p,h)}g.linkProgram(p);return p};
    this.p1=prog(VS,FS);this.p2=prog(PV,PF);this.p3=prog(TV,TF);this.u=(p,n)=>g.getUniformLocation(p,n);
    this.va=g.createVertexArray();g.bindVertexArray(this.va);g.bindBuffer(g.ARRAY_BUFFER,g.createBuffer());g.bufferData(g.ARRAY_BUFFER,v,g.STATIC_DRAW);g.enableVertexAttribArray(0);g.vertexAttribPointer(0,3,g.FLOAT,false,28,0);g.enableVertexAttribArray(1);g.vertexAttribPointer(1,3,g.FLOAT,false,28,12);g.enableVertexAttribArray(2);g.vertexAttribPointer(2,1,g.FLOAT,false,28,24);g.bindBuffer(g.ELEMENT_ARRAY_BUFFER,g.createBuffer());g.bufferData(g.ELEMENT_ARRAY_BUFFER,ix,g.STATIC_DRAW);
    this.vb=g.createVertexArray();g.bindVertexArray(this.vb);this.pb=g.createBuffer();g.bindBuffer(g.ARRAY_BUFFER,this.pb);g.enableVertexAttribArray(0);g.vertexAttribPointer(0,4,g.FLOAT,false,32,0);g.enableVertexAttribArray(1);g.vertexAttribPointer(1,4,g.FLOAT,false,32,16);if(opt.cover){const T=[];for(let i=0;i<4096;i++){const kinds=[4,.12,.8,0][opt.cover[i]];for(let q=0;q<kinds;q++){if(kinds<1&&rnd(i*5.3)>kinds)continue;const r=(i>>6)+rnd(i*3.1+q*7.7)-.5,c=(i&63)+rnd(i*9.7+q*3.3)-.5,z=this.at(clamp(r,0,63),clamp(c,0,63));T.push(...z,.025+.020*rnd(i+q*2.9),rnd(i*1.7+q),0)}}
      this.trees=T.length/6;this.vt=g.createVertexArray();g.bindVertexArray(this.vt);g.bindBuffer(g.ARRAY_BUFFER,g.createBuffer());g.bufferData(g.ARRAY_BUFFER,new Float32Array(T),g.STATIC_DRAW);g.enableVertexAttribArray(0);g.vertexAttribPointer(0,4,g.FLOAT,false,24,0);g.enableVertexAttribArray(1);g.vertexAttribPointer(1,2,g.FLOAT,false,24,16)}
    g.bindVertexArray(null);
    const tex=()=>{const x=g.createTexture();g.bindTexture(g.TEXTURE_2D,x);g.texParameteri(g.TEXTURE_2D,g.TEXTURE_MIN_FILTER,g.LINEAR_MIPMAP_LINEAR);g.texParameteri(g.TEXTURE_2D,g.TEXTURE_MAG_FILTER,g.LINEAR);g.texParameteri(g.TEXTURE_2D,g.TEXTURE_WRAP_S,g.CLAMP_TO_EDGE);g.texParameteri(g.TEXTURE_2D,g.TEXTURE_WRAP_T,g.CLAMP_TO_EDGE);return x};
    this.ta=tex();this.tb=tex();this.A=new Uint8Array(N*N*4);this.B=new Uint8Array(N*N*4);this.hot=[];this.wind=[-.6,0];this.run=null;this.s=0}
  raw(y,x){const i=Math.min(62,Math.floor(y)),j=Math.min(62,Math.floor(x)),f=sm(0,1,y-i),g=sm(0,1,x-j),e=this.e;f;return (e[i*N+j]*(1-(x-j))+e[i*N+j+1]*(x-j))*(1-(y-i))+(e[(i+1)*N+j]*(1-(x-j))+e[(i+1)*N+j+1]*(x-j))*(y-i)}
  at(r,c,up=0){const y=clamp(Math.round(r/63*(M-1)),0,M-1),x=clamp(Math.round(c/63*(M-1)),0,M-1);return[c/63*2-1,this.grid[y*M+x]+up,1-r/63*2]}
  /** A run: A arrival, O out, L fire line (steps, 255 = never); s is the time in steps and may be a fraction. */
  fire(run,s){this.run=run;this.s=s;this.hot=[];if(!run){this.A.fill(0);return}for(let i=0;i<4096;i++){const a=run.A[i],o=run.O[i],l=run.L?run.L[i]:255,f=a<255?sm(a-.9,a+.5,s)*(1-sm(o-.6,o+.7,s)):0;this.A[i*4]=f*255;this.A[i*4+1]=a<255?sm(a,a+1.6,s)*255:0;this.A[i*4+2]=l<255?sm(l-.4,l+.4,s)*255:0;if(f>.25)this.hot.push(i,f)}}
  /** Chance map (0-1 per cell) and which ground is unseen (0-1). */
  belief(p,unseen){for(let i=0;i<4096;i++){this.B[i*4]=p?p[i]*255:0;this.B[i*4+1]=unseen?unseen[i]*255:0}}
  parts(t){const o=[],n=this.hot.length/2,W=this.wind;if(n){
      const cap=Math.min(n,520);for(let q=0;q<cap;q++){const j=n>cap?Math.floor(q*n/cap):q,i=this.hot[j*2],f=this.hot[j*2+1];for(let z=0;z<2;z++){const h=rnd(i*3+z),p=this.at((i>>6)+rnd(i+z*9)-.5,(i&63)+rnd(i*7+z)-.5),sz=(.055+.05*h)*(.85+.15*Math.sin(t*9+h*40))*f;o.push(p[0],p[1]+sz*.42,p[2],sz,1,.75*f,h,0)}}
      for(let q=0;q<Math.round(150*this.smoke);q++){const T=5+4*rnd(q),a=(t/T+rnd(q+.3)),k=Math.floor(a),u=a-k,i=this.hot[Math.floor(rnd(q*13+k*7)*n)*2],p=this.at((i>>6),(i&63)),h=.05+u*.55;o.push(p[0]+W[0]*u*.55+(rnd(q+k)-.5)*.1*u,p[1]+h,p[2]-W[1]*u*.55+(rnd(q*3+k)-.5)*.1*u,.13+.34*u,2,.20*Math.sin(Math.PI*u),rnd(q),(1-u)*(1-u)*.8)}
      for(let q=0;q<Math.min(420,60+n*3);q++){const T=1.6+2.2*rnd(q+.7),a=t/T+rnd(q+.1),k=Math.floor(a),u=a-k,i=this.hot[Math.floor(rnd(q*17+k*11)*n)*2],p=this.at((i>>6)+rnd(q+k)-.5,(i&63)+rnd(q-k)-.5),x=Math.sin(u*7+q)*.02;o.push(p[0]+W[0]*u*.42+x,p[1]+.02+u*(.16+.3*rnd(q*5+k)),p[2]-W[1]*u*.42+x*.6,.010+.012*rnd(q*2+k),0,(1-u)*(.7+.3*Math.sin(t*20+q)),0,0)}}
    return new Float32Array(o)}
  matrix(){const c=this.cam,w=this.cv.width,h=this.cv.height,e=[c.at[0]+c.dist*Math.cos(c.el)*Math.sin(c.az),c.at[1]+c.dist*Math.sin(c.el),c.at[2]+c.dist*Math.cos(c.el)*Math.cos(c.az)];this.eye=e;let p=persp(c.fov,w/h,.05,12);if(c.shift){p[8]=-c.shift[0];p[9]=-c.shift[1]}return this.vp=mul(p,look(e,c.at))}
  /** Screen position (0-1, 0-1) of a grid place; the third value is the distance. */
  project(r,c,up=0){const p=[...this.at(r,c,up),1],o=[0,0,0,0];for(let i=0;i<4;i++)for(let k=0;k<4;k++)o[i]+=this.vp[k*4+i]*p[k];return[o[0]/o[3]*.5+.5,.5-o[1]/o[3]*.5,o[3]]}
  draw(t){const g=this.g,w=this.cv.width,h=this.cv.height;g.viewport(0,0,w,h);g.clearColor(...this.bg,1);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);const m=this.matrix();
    g.enable(g.DEPTH_TEST);g.disable(g.BLEND);g.depthMask(true);g.useProgram(this.p1);[[0,this.ta,this.A,"A"],[1,this.tb,this.B,"B"]].forEach(([i,x,d,n])=>{g.activeTexture(g.TEXTURE0+i);g.bindTexture(g.TEXTURE_2D,x);g.texImage2D(g.TEXTURE_2D,0,g.RGBA,N,N,0,g.RGBA,g.UNSIGNED_BYTE,d);g.generateMipmap(g.TEXTURE_2D);g.uniform1i(this.u(this.p1,n),i)});
    g.uniformMatrix4fv(this.u(this.p1,"vp"),false,m);g.uniform1f(this.u(this.p1,"t"),t%600);g.uniform1f(this.u(this.p1,"ghost"),this.ghost);g.uniform1f(this.u(this.p1,"fog"),this.fog);g.uniform1f(this.u(this.p1,"lift"),this.lift);g.uniform3f(this.u(this.p1,"eye"),...this.eye);g.uniform3f(this.u(this.p1,"bg"),...this.bg);g.bindVertexArray(this.va);g.drawElements(g.TRIANGLES,this.count,g.UNSIGNED_INT,0);
    if(this.trees&&!this.bare){g.useProgram(this.p3);g.uniformMatrix4fv(this.u(this.p3,"vp"),false,m);g.uniform1f(this.u(this.p3,"px"),h*1.2);g.uniform1i(this.u(this.p3,"A"),0);g.uniform3f(this.u(this.p3,"bg"),...this.bg);g.bindVertexArray(this.vt);g.drawArrays(g.POINTS,0,this.trees)}
    if(this.ghost<1){const p=this.parts(t);if(p.length){g.useProgram(this.p2);g.uniformMatrix4fv(this.u(this.p2,"vp"),false,m);g.uniform1f(this.u(this.p2,"px"),h*1.2);g.uniform1f(this.u(this.p2,"t"),t%600);g.enable(g.BLEND);g.blendFunc(g.ONE,g.ONE_MINUS_SRC_ALPHA);g.depthMask(false);g.bindVertexArray(this.vb);g.bindBuffer(g.ARRAY_BUFFER,this.pb);g.bufferData(g.ARRAY_BUFFER,p,g.DYNAMIC_DRAW);g.drawArrays(g.POINTS,0,p.length/8);g.depthMask(true)}}
    g.bindVertexArray(null)}
}
/** Where a unit is at time s (steps), and its way: {pos:[r,c], way:[[r,c]...], busy}. u = [row,col,target,done,ready,km,trips,via] */
function crew(u,unit_,s){let p=[u[0],u[1]];if(u[2]<0)return{pos:p,way:null};const T=[u[2]>>6,u[2]&63],W=u[7]>=0?[u[7]>>6,u[7]&63]:null,h=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1])*100,l1=W?h(p,W):0,l2=h(W||p,T),o=W||p,z=l2/100,f=z?Math.min(3,z)/z:0,E=[T[0]+(o[0]-T[0])*f,T[1]+(o[1]-T[1])*f],d=(l1+l2)/unit_.speed_m_per_min,go=clamp(d?(s*10-(u[3]-unit_.capacity_cells-d))/d:1)*(l1+l2),mix=(a,b,k)=>[a[0]+(b[0]-a[0])*k,a[1]+(b[1]-a[1])*k],l3=l2*(1-f);
  return{pos:W&&go<l1?mix(p,W,go/l1):mix(o,E,l3?clamp((go-l1)/l3):1),way:W?[p,W,E]:[p,E],work:go-l1>=l3-1,target:T}}
window.FireScene=Scene;window.fireCrew=crew;window.fireMath={clamp,sm,rnd};
})();
