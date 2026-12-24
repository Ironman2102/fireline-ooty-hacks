"use strict";
/* The home page: a real saved run of the planner, played on the terrain in 3D. */
function home(){
  const R0=S.first,sec=$("home"),gl=$("hero_gl"),ov=$("hero_ov"),calm=matchMedia("(prefers-reduced-motion:reduce)").matches,{clamp,sm}=fireMath;let sc;
  try{sc=new FireScene(gl,bytes(S.elevation),{cover:S.cover})}catch(e){sec.classList.add("flat")}
  const run_={A:bytes(R0.arrival),O:bytes(R0.out),L:bytes(R0.line)},last=R0.steps-1,wind=R0.wind[0],PLAY=30,HOLD=7;let mx=0,my=0,cx=0,cy=0,t0=null;
  const count=s=>{let b=0,h=0;for(let i=0;i<4096;i++)if(run_.A[i]<=s){h++;b+=run_.O[i]>s}return[b,h]};
  sec.onpointermove=e=>{mx=e.clientX/innerWidth-.5;my=e.clientY/innerHeight-.5};
  function paint(ms){
    const t=(ms-(t0??=ms))/1000+3,cyc=PLAY+HOLD,u=t%cyc,s=calm?last*.45:last*clamp(u/PLAY),fade=calm?1:Math.min(sm(0,1.2,u),1-sm(cyc-1.2,cyc,u)),d=Math.min(devicePixelRatio||1,1.5),w=gl.clientWidth,h=gl.clientHeight;
    for(const c of[gl,ov])if(c.width!==Math.round(w*d)||c.height!==Math.round(h*d)){c.width=Math.round(w*d);c.height=Math.round(h*d)}
    cx+=(mx-cx)*.04;cy+=(my-cy)*.04;const wide=w>900;
    sc.cam={az:.35+Math.sin(t*.035)*.35+cx*.25,el:.55-cy*.12,dist:wide?2.25:3.1,at:[-.12,.12,.02],fov:.72,shift:wide?[.30,-.04]:[0,.16]};sc.wind=[wind[0]/8,wind[1]/8];sc.fire(run_,s);sc.draw(t);
    const x=ov.getContext("2d");x.setTransform(d,0,0,d,0,0);x.clearRect(0,0,w,h);x.globalAlpha=fade;gl.style.opacity=.15+.85*fade;
    const U=R0.units[Math.min(last,Math.floor(s))],to=(p,up=.012)=>{const q=sc.project(p[0],p[1],up);return[q[0]*w,q[1]*h]};
    U.forEach((v,j)=>{const c=fireCrew(v,S.units[j],s);if(c.way){x.beginPath();for(let k=1;k<c.way.length;k++){const a=c.way[k-1],b=c.way[k],n=24;for(let i=0;i<=n;i++){const q=to([a[0]+(b[0]-a[0])*i/n,a[1]+(b[1]-a[1])*i/n]);k===1&&i===0?x.moveTo(...q):x.lineTo(...q)}}x.setLineDash([2,7]);x.lineDashOffset=-t*14;x.lineCap="round";x.lineWidth=2.2;x.strokeStyle="#cfe6ffcc";x.stroke();x.setLineDash([])}
      const[a,b]=to(c.pos);if(c.work){x.beginPath();x.arc(a,b,9+((t*1.2+j*.3)%1)*16,0,7);x.strokeStyle=`rgba(124,196,255,${.7*(1-(t*1.2+j*.3)%1)})`;x.lineWidth=2;x.stroke()}
      x.beginPath();x.arc(a,b,6.5,0,7);x.fillStyle="#0d1214";x.fill();x.lineWidth=3;x.strokeStyle="#fff";x.stroke();x.font="600 13px Segoe UI,sans-serif";x.fillStyle="#fff";x.shadowColor="#000";x.shadowBlur=6;x.fillText(R0.names[j],a+12,b+5);x.shadowBlur=0});
    if(wide){x.globalCompositeOperation="destination-in";const q=x.createLinearGradient(w*.33,0,w*.46,0);q.addColorStop(0,"#0000");q.addColorStop(1,"#000");x.globalAlpha=1;x.fillStyle=q;x.fillRect(0,0,w,h);x.globalCompositeOperation="source-over"}
    else{const y=sec.querySelector(".heroText").offsetTop,z=document.querySelector("header").offsetHeight,q=x.createLinearGradient(0,0,0,h);(y-z<90?[[0,"#0000"]]:[[z/h,"#0000"],[(z+30)/h,"#000"],[(y-50)/h,"#000"],[(y-10)/h,"#0000"]]).forEach(a=>q.addColorStop(clamp(a[0]),a[1]));x.globalCompositeOperation="destination-in";x.globalAlpha=1;x.fillStyle=q;x.fillRect(0,0,w,h);x.globalCompositeOperation="source-over"}   // keep routes off the text and the tabs
    const[b,hh]=count(s);$("h_clock").textContent=clock(Math.floor(s));$("h_burn").textContent=b+" ha";$("h_reach").textContent=hh+" ha";$("h_state").textContent=b?(s<3?"Crews getting ready":"Crews at work"):"Fire is out";$("h_bar").style.transform=`scaleX(${s/last})`}
  let on=false;const loop=ms=>{if(!on)return;paint(ms);if(!calm)requestAnimationFrame(loop)};
  if(calm&&sc)addEventListener("resize",()=>on&&requestAnimationFrame(paint));if(sc)new IntersectionObserver(e=>{const v=e[0].isIntersecting;if(v&&!on){on=true;requestAnimationFrame(loop)}else if(!v)on=false}).observe(gl);
  // sections come alive as they are reached
  const io=new IntersectionObserver(E=>E.forEach(e=>{if(e.isIntersecting){e.target.classList.add("live");io.unobserve(e.target);e.target.querySelectorAll("[data-n]").forEach(n=>{const v=+n.dataset.n,a=performance.now(),f=q=>{const k=calm?1:clamp((q-a)/1400),z=1-(1-k)**3;n.textContent=Math.round(v*z).toLocaleString();if(k<1)requestAnimationFrame(f)};requestAnimationFrame(f)})}}),{threshold:.35});
  const late=S.compare.late_60min,avg=s=>{const q=late.filter(r=>r.strategy===s);return q.reduce((a,r)=>a+r.burned_ha,0)/q.length},all=Object.values(S.compare).flat(),bad=s=>{const q=all.filter(r=>r.strategy===s);return[q.reduce((a,r)=>a+(r.orders_into_fire||0),0),q.reduce((a,r)=>a+r.deployments,0)]};
  const top=avg("no_action");$("h_bars").innerHTML=[["Nobody sent","no_action"],["Simple rule","threat_rule"],["Trained rule","trained_rule"],["Fireline","optimised"]].map(([n,k])=>`<div class="hb${k==="optimised"?" us":""}"><span>${n}</span><i style="--w:${avg(k)/top}"></i><b><span data-n="${avg(k)}">0</span> ha</b></div>`).join("");
  const a=bad("optimised"),z=bad("threat_rule");$("h_safe").innerHTML=`Fire met the crew in <b>${a[0]} of ${a[1].toLocaleString()}</b> of our orders. With the simple rule it was <b>${z[0]} of ${z[1].toLocaleString()}</b>.`;
  sec.querySelectorAll(".reveal").forEach(e=>io.observe(e));sec.querySelectorAll("[data-go]").forEach(b=>b.onclick=()=>{document.querySelector(`[data-tab=${b.dataset.go}]`).click();scrollTo(0,0)});
  window.homePaint=paint;
}
