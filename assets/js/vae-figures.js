// Small, self-contained SVG experiments for the VAE notes.
(() => {
  'use strict';
  const curve = 'var(--curve)', accent = 'var(--accent)', axis = 'var(--axis)';
  const ink = 'var(--heading)', paper = 'var(--paper)';
  const seq = (n, fn) => Array.from({length:n}, (_, i) => fn(i)).join('');
  const fmt = (x, d=2) => x.toFixed(d).replace('-', '−');
  const line = (x,y,X,Y,c=axis,w=1,extra='') =>
    `<line x1="${x}" y1="${y}" x2="${X}" y2="${Y}" stroke="${c}" stroke-width="${w}" ${extra}/>`;
  const dot = (x,y,r,c,extra='') =>
    `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" ${extra}/>`;
  const path = (d,c,w=2,extra='') =>
    `<path d="${d}" stroke="${c}" stroke-width="${w}" ${extra}/>`;
  const label = (x,y,value,anchor='middle',cls='') =>
    `<text x="${x}" y="${y}" text-anchor="${anchor}" class="${cls}">${value}</text>`;
  const bar = (x,y,w,h,c,opacity=1) =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}" opacity="${opacity}"/>`;
  const dashed = 'stroke-dasharray="5 5"';
  const halo = 'stroke="var(--paper)" stroke-width="2"';
  const round = x => Math.round(10*x)/10;
  function normal() {
    return Math.sqrt(-2*Math.log(1-Math.random())) * Math.cos(2*Math.PI*Math.random());
  }

  function setup(id, description) {
    const fig = document.getElementById(id);
    const plot = fig.querySelector('.plot');
    const header = fig.querySelector('.fig-head');
    const controls = document.createElement('div');
    controls.className = 'fig-inputs';
    const data = document.createElement('div');
    data.className = 'fig-data';
    const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
    svg.setAttribute('role','img');
    svg.setAttribute('aria-label',description);
    plot.append(svg);
    fig.hidden = false;
    let draw, stop = () => {};
    let width = plot.clientWidth;
    function render() { draw(Math.max(250,width)); }
    const resize = new ResizeObserver(() => {
      if (width !== plot.clientWidth) { width = plot.clientWidth; requestAnimationFrame(render); }
    });
    function frame(w,h,content) {
      svg.setAttribute('viewBox',`0 0 ${w} ${h}`);
      svg.innerHTML = content;
    }
    function stats(...values) {
      if (!data.parentNode) plot.append(data);
      data.innerHTML = values.map(([name,v]) => `<span>${name} <b>${v}</b></span>`).join('');
    }
    function button(name,action,where=header) {
      const el = document.createElement('button');
      el.type = 'button';
      el.textContent = name;
      el.onclick = action;
      where.append(el);
      return el;
    }
    function slider(name, min, max, step, initial, digits=2) {
      if (!controls.parentNode) plot.after(controls);
      const wrap = document.createElement('label');
      const inputId = id+'-'+controls.childElementCount;
      wrap.htmlFor = inputId;
      wrap.innerHTML = `<span>${name}</span><output for="${inputId}" aria-live="off"></output>` +
        `<input id="${inputId}" type="range" min="${min}" max="${max}" step="${step}" value="${initial}" aria-label="${name}">`;
      controls.append(wrap);
      const input = wrap.querySelector('input');
      const output = wrap.querySelector('output');
      const update = () => { output.value = fmt(input.valueAsNumber,digits); };
      update();
      input.oninput = () => { stop(); update(); render(); };
      return {
        get value() { return input.valueAsNumber; },
        set value(x) { input.value = x; update(); }
      };
    }
    function animate(tick) {
      const reduce = matchMedia('(prefers-reduced-motion: reduce)');
      let playing = !reduce.matches, visible = false, raf, previous, time = 0;
      const play = button('', () => { playing = !playing; sync(); });
      function loop(now) {
        if (previous == null) previous = now;
        if (now-previous >= 32) {
          time += Math.min(now-previous,80) / 1000;
          previous = now;
          tick(time);
        }
        raf = requestAnimationFrame(loop);
      }
      function sync() {
        play.textContent = playing ? 'Ⅱ  Pause' : '▶  Play';
        cancelAnimationFrame(raf);
        previous = null;
        if (playing && visible && !document.hidden) raf = requestAnimationFrame(loop);
      }
      stop = () => { if (playing) { playing = false; sync(); } };
      new IntersectionObserver(([entry]) => {
        visible = entry.isIntersecting;
        sync();
      }).observe(plot);
      document.addEventListener('visibilitychange',sync);
      reduce.addEventListener('change', () => { if (reduce.matches) stop(); });
      sync();
    }
    return { svg, frame, stats, button, slider, controls, animate, render, pause:()=>stop(),
      start(fn) { draw = fn; render(); resize.observe(plot); }
    };
  }

  function inverseSampling() {
    const fig = setup('inverse-sampling','Twenty evenly spaced inputs map to three outcomes. Each interval length gives the probability below it.');
    const middle = fig.slider('Probability of B',.1,.8,.1,.5,1);
    let phase = .55;
    function position() {
      fig.svg.querySelectorAll('[data-flow]').forEach(node=>{
        const x = +node.dataset.flow;
        node.setAttribute('transform',`translate(${x*phase} ${phase*106})`);
      });
    }
    fig.start(w => {
      const left = 19, span = w-2*left;
      const n = Math.round((1-middle.value)*10);
      const bounds = [0,n,20-n,20];
      const x = i => left + span*i/20;
      const colors = [curve,accent,ink];
      let content = label(w/2,23,'Uniform input','middle','em') +
        label(left,23,'0') + label(w-left,23,'1');
      for(let i=0;i<3;i++) {
        const a=bounds[i], b=bounds[i+1], c=colors[i], tx=left+span*(i+.5)/3;
        content += bar(x(a),33,x(b)-x(a),16,c,.16) +
          seq(b-a,j => {
            const sx=x(a+j+.5);
            return line(sx,41,tx,147,c,1,'opacity=".29"') +
              dot(sx,41,2.5,c) + dot(sx,41,4,c,`data-flow="${tx-sx}"`);
          }) + dot(tx,147,6,c,halo) + label(tx,177,'ABC'[i]+' · '+(b-a)*5+'%','middle','em');
      }
      fig.frame(w,194,content);
      position();
    });
    fig.animate(t => {
      phase = .5-.5*Math.cos(Math.PI*Math.min(1,((t+1.3)%3.6)/2.5));
      position();
    });
  }

  function decoderNoise() {
    const fig = setup('decoder-noise','Gaussian noise spreads samples from a sinusoidal curve into a two-dimensional cloud.');
    const scale = fig.slider('Observation noise σₓ',0,.55,.01,.2);
    const samples = Array.from({length:460},()=>[normal(),normal(),normal()]);
    let unit, points;
    function scatter() {
      const distance = unit * scale.value;
      points.forEach((node,i)=>{
        const [,a,b] = samples[i];
        node.setAttribute('transform',`translate(${round(a*distance)} ${round(b*distance)})`);
      });
    }
    fig.start(w=>{
      unit = Math.min((w-30)/6.4,68);
      const h = Math.ceil(unit*4.35)+44;
      const x = z => w/2+unit*z, y = v => (h-20)/2-unit*v;
      const trace = seq(241,i=>{
        const z = (i/240-.5)*w/unit;
        return (i?'L':'M')+round(x(z))+' '+round(y(Math.sin(2*z)));
      });
      fig.frame(w,h,
        line(12,y(0),w-12,y(0),axis,1,'opacity=".48"') +
        line(w/2,8,w/2,h-33,axis,1,'opacity=".48"') +
        seq(samples.length,i=>dot(round(x(samples[i][0])),round(y(Math.sin(2*samples[i][0]))),2.35,curve,'opacity=".50"')) +
        path(trace,accent,2.2) +
        bar(0,h-30,w,30,'var(--wash)') + line(w/2-100,h-16,w/2-82,h-16,accent,2.5) +
        label(w/2-75,h-12,'Mean curve','start') + dot(w/2+21,h-16,3,curve) + label(w/2+30,h-12,'Samples','start'));
      points = [...fig.svg.querySelectorAll('circle')].slice(0,-1);
      scatter();
    });
    fig.animate(t=>{
      const s = .55*(1-Math.cos(Math.min(2*Math.PI,(t+1.64)%9 * Math.PI/4)))/2;
      if (Math.round(s*100) !== Math.round(scale.value*100)) {
        scale.value = s;
        scatter();
      }
    });
  }

  function logBias() {
    const fig = setup('log-bias','The log of the average is −0.693. The average log is −1.204. Jensen’s gap is 0.511.');
    fig.start(w=>{
      const h = w>450 ? 244 : 212;
      const x = a => 14+(w-28)*a, y = a => 24-Math.log(a)*(h-64)/2.4;
      const mid = w/2, high = y(.5), low = (y(.1)+y(.9))/2;
      const graph = seq(151,i=>{
        const a=.08+.92*i/150;
        return (i?'L':'M')+round(x(a))+' '+round(y(a));
      });
      fig.frame(w,h,
        line(14,h-29,w-14,h-29) + label(16,24,'log','start','em') +
        seq(3,i=>{
          const a=[.1,.5,.9][i];
          return line(x(a),y(a),x(a),h-29,axis,1,dashed) + label(x(a),h-9,a);
        }) +
        path(graph,curve,2.6) + line(x(.1),y(.1),x(.9),y(.9),accent,2,dashed) +
        dot(x(.1),y(.1),4,ink) + dot(x(.9),y(.9),4,ink) +
        line(mid,low,mid,high,ink,2.5) + dot(mid,high,5,curve,halo) + dot(mid,low,5,accent,halo) +
        label(mid-5,high-14,'Log of mean','end','em') + label(mid+7,low+19,'Mean of logs','start','em'));
      fig.stats(['Log of mean','−0.693'],['Mean of logs','−1.204'],['Gap','0.511']);
    });
  }

  function importanceWeights() {
    const fig = setup('importance-weights','Normalized importance weights for 32 samples, ordered by latent value from left to right.');
    const mean = fig.slider('Proposal mean',-3,3,.05,2.25);
    const sample = () => Array.from({length:32}, normal).sort((a,b)=>a-b);
    let noise = sample();
    fig.button('Resample',()=>{ noise=sample(); fig.render(); });
    fig.start(w=>{
      // A shared normalizing factor cancels from these relative weights.
      const weights = noise.map(e=>Math.exp(-mean.value*e));
      const sum = weights.reduce((a,b)=>a+b,0);
      const largest = Math.max(...weights)/sum;
      const step = (w-36)/weights.length;
      const ceiling = Math.ceil(largest*20)/20;
      const scale = 126 / ceiling;
      const equal = 165-scale/32;
      fig.frame(w,202,
        label(18,22,'Share of total weight','start','em') +
        label(w-18,22,fmt(ceiling*100,0)+'%','end') + line(16,39,w-16,39,axis,1,'opacity=".4"') +
        seq(weights.length,i=>{
          const h = scale*weights[i]/sum;
          return bar(18+i*step+1,165-h,step-2,h,weights[i]/sum===largest && mean.value!==0 ? accent : curve,.86);
        }) +
        line(16,165,w-16,165) + line(16,equal,w-16,equal,ink,1.3,dashed) +
        label(18,188,'Smallest z','start') + label(w-18,188,'Largest z','end'));
      fig.stats(['Dashed line','equal shares'],['Largest share',fmt(largest*100,2)+'%']);
    });
  }

  function posteriorRoles() {
    const fig = setup('posterior-roles','Gaussian proposal q and posterior with variance 0.2. The posterior mean is 1. The exact log likelihood gradient is 0.10.');
    const mean = fig.slider('Mean of q',0,2,.05,.5);
    fig.button('Match posterior',()=>{ mean.value=1; fig.render(); },fig.controls);
    fig.button('Same gradient',()=>{ mean.value=.25; fig.render(); },fig.controls);
    fig.start(w=>{
      const m=mean.value, gap=2.5*(m-1)**2;
      const x = z => 16+(w-32)*(z+1.5)/5;
      const density = (center,c,extra='') => {
        const d = seq(241,i=>{
          const z=i/48-1.5;
          return (i?'L':'M')+round(x(z))+' '+round(164-115*Math.exp(-2.5*(z-center)**2));
        });
        return path(d+'V164H16Z','none',0,'fill="'+c+'" opacity=".1"') + path(d,c,2.5,extra);
      };
      fig.frame(w,204,
        line(w/2-94,21,w/2-70,21,accent,2.5,dashed) + label(w/2-64,25,'Posterior','start') +
        line(w/2+28,21,w/2+52,21,curve,2.5) + label(w/2+58,25,'q','start') +
        density(m,curve) + density(1,accent,dashed) + line(16,164,w-16,164) +
        seq(5,i=>label(x(i-1),185,fmt(i-1,0))) + label(w-12,185,'z'));
      // X|z ~ N(theta*z, 1) at theta=2, x=2.5. Only the proposal mean changes.
      fig.stats(['Relative variance',fmt(Math.expm1(2*gap),3)],
        ['Unweighted gradient',fmt(2.5*m-2*(m*m+.2),3)],['ELBO gap',fmt(gap,3)+' nats']);
    });
  }

  function elboGap() {
    const fig = setup('elbo-gap','A fixed standard normal posterior and an adjustable Gaussian encoder. The KL divergence is the distance between the ELBO and log evidence below.');
    const mu = fig.slider('Encoder mean',-2.5,2.5,.05,1.5);
    const sigma = fig.slider('Standard deviation',.5,2,.05,.75);
    fig.button('Match posterior',()=>{ mu.value=0; sigma.value=1; fig.render(); },fig.controls);
    fig.start(w=>{
      const m=mu.value, s=sigma.value;
      const gap = (m*m + s*s - 1 - 2*Math.log(s))/2;
      const x = z => w/2+(w-36)*z/10;
      const density = (mean,sd,c,extra) => {
        const d = seq(241,i=>{
          const z=(i/240-.5)*10;
          const h=64*Math.exp(-.5*((z-mean)/sd)**2)/sd;
          return (i?'L':'M')+round(x(z))+' '+round(169-h);
        });
        return path(d+'V169H18Z','none',0,`fill="${c}" opacity=".11"`) + path(d,c,2.5,extra);
      };
      const end = w-23, start = end-gap*(w-46)/4;
      fig.frame(w,264,
        line(w/2-104,21,w/2-83,21,accent,2.5,dashed) + label(w/2-77,25,'Posterior','start') +
        line(w/2+12,21,w/2+33,21,curve,2.5) + label(w/2+40,25,'Encoder','start') +
        density(m,s,curve,'') + density(0,1,accent,dashed) + line(18,169,w-18,169) +
        seq(5,i=>label(x(i*2-4),188,fmt(i*2-4,0))) +
        line(23,231,end,231,axis,1.2) + line(start,231,end,231,curve,4) +
        dot(end,231,6,accent,halo) + dot(start,231,4,ink,halo) +
        label(end,216,'Log evidence  −2','end','em') +
        label(start,254,'ELBO  '+fmt(-2-gap,3),start>w*.6?'end':'start','em'));
      fig.stats(['KL gap',fmt(gap,3)+' nats']);
    });
  }

  function fixedNoise() {
    const fig = setup('fixed-noise','Lines connect fixed standard normal draws to their transformed values under a one-dimensional encoder.');
    const mu = fig.slider('Mean',-2,2,.05,.6);
    const sigma = fig.slider('Standard deviation',.2,2,.05,1.3);
    const sample = () => Array.from({length:23},normal);
    let eps = sample();
    fig.button('Resample',()=>{ eps=sample(); fig.render(); });
    fig.start(w=>{
      const transform = e => mu.value + sigma.value*e;
      const extent = Math.ceil(2+2*Math.max(...eps.map(Math.abs)));
      const x = t => w/2 + (w-42)*t/(2*extent);
      const rail = (y,offset) => line(18,y,w-18,y) + [-extent,0,extent].map(t=>
        line(x(t),y-4,x(t),y+4)+label(x(t),y+offset,fmt(t,0))).join('');
      const link = (e,focus) => {
        const a=x(e), b=x(transform(e)), c=focus?accent:curve;
        return line(a,56,b,157,c,focus?2.8:1.1,focus?'':'opacity=".32"') +
          dot(a,56,focus?6:3,c,focus?halo:'')+dot(b,157,focus?6:3,c,focus?halo:'');
      };
      fig.frame(w,210,
        label(w/2,20,'Fixed noise ε','middle','em') + rail(56,-11) +
        label(w/2,200,'Latent value z','middle','em') + rail(157,20) +
        line(w/2,56,x(mu.value),157,ink,1.5,dashed) +
        eps.slice(1).map(e=>link(e,false)).join('') + link(eps[0],true));
      fig.stats(['Highlighted z',`${fmt(mu.value)} + ${fmt(sigma.value)} × (${fmt(eps[0])}) ≈ ${fmt(transform(eps[0]))}`]);
    });
  }


  // An explicit map from two coordinates to a vector portrait.
  function portrait(expression, tilt) {
    const smile = expression/2;
    const corners = 29-6*smile;
    const eyes = [-1,1].map(side=>`
      <g transform="scale(${side} 1)">
        <path d="M11 -9 Q21 ${-15+smile*3} 32 -9" stroke="#283e58" stroke-width="3.3"/>
        <path d="M11 2 Q21 ${-6+smile*3} 31 2 Q21 8 11 2" fill="#fff"/>
        <ellipse cx="21" cy="2" rx="4.2" ry="${4.8-1.1*smile}" fill="#243d59"/>
        <circle cx="22.5" cy=".5" r="1.2" fill="white"/>
        <path d="M11 2 Q21 ${-6+smile*3} 31 2" stroke="#263f5b" stroke-width="2"/>
        <ellipse cx="31" cy="${14-2*smile}" rx="9" ry="4.5" fill="#d4856a" opacity=".32"/>
      </g>`).join('');
    return `<circle r="99" fill="#d4e5f4"/>
      <clipPath id="portrait-crop"><circle r="99"/></clipPath>
      <g clip-path="url(#portrait-crop)">
        <path fill="#577da9" d="M-88 107 Q-84 69 -49 63 L-18 55 H18 L49 63 Q84 69 88 107Z"/>
        <path fill="#375c84" d="M-38 60 Q-25 101 30 69 L39 60 L0 52Z"/>
        <path fill="#e8b597" d="M-18 29 L-21 60 Q-2 85 21 60 L18 29Z"/>
        <path fill="#c5856d" d="M-18 28 L-20 53 Q-2 67 19 47 L18 28Z"/>
        <g transform="translate(0 -10) rotate(${tilt*10})">
          <path fill="#223b55" d="M-48 15 Q-68 -40 -32 -60 Q12 -88 41 -48 Q65 -32 47 21Z"/>
          <ellipse cx="-47" cy="7" rx="11" ry="14" fill="#e6aa8b"/>
          <ellipse cx="47" cy="7" rx="11" ry="14" fill="#e6aa8b"/>
          <path fill="#f3c6a7" d="M-46 -18 Q-49 28 -29 43 Q0 69 29 43 Q49 28 46 -18 Q49 -57 0 -57 Q-49 -57 -46 -18"/>
          <path fill="#253f5c" d="M-48 7 Q-54 -38 -41 -51 Q-32 -77 12 -72 Q34 -70 38 -79 Q43 -66 36 -58 Q61 -48 49 1 Q42 -21 28 -39 Q7 -15 -33 -20 Q-42 -18 -48 7"/>
          <path stroke="#496987" stroke-width="3.1" d="M-31 -42 Q-22 -55 4 -56 M-16 -38 Q8 -39 21 -52"/>
          ${eyes}
          <path d="M0 1 L-3 14 Q0 16 4 14" stroke="#c6846b" stroke-width="2"/>
          <path d="M-15 ${corners} Q0 ${29+10*smile} 15 ${corners} Q0 ${29+3*smile} -15 ${corners}" fill="white" stroke="#9e5349" stroke-width="2.1"/>
        </g>
        <path d="M-32 62 Q-1 94 32 62" stroke="#9ab6d8" stroke-width="4"/>
      </g>`;
  }

  function latentFaces() {
    const fig = setup('latent-faces','A two-dimensional latent plane next to a hand-drawn face. The first coordinate changes expression and the second tilts the head.');
    const a = fig.slider('Expression · z₁',-2,2,.01,1.6);
    const b = fig.slider('Head tilt · z₂',-2,2,.01,0);
    // HTML hit area keeps touch-action scoped to the plane on mobile browsers.
    const pad = document.createElement('div');
    pad.setAttribute('data-pad','');
    fig.svg.after(pad);
    let unit,cx,cy;
    function update() {
      const x = cx+unit*a.value, y = cy-unit*b.value;
      fig.svg.querySelector('[data-location]').setAttribute('transform',`translate(${x} ${y})`);
      fig.svg.querySelector('[data-portrait]').innerHTML = portrait(a.value,b.value);
    }
    fig.start(w=>{
      const size=Math.min(217,(w-48)/2);
      pad.style.width = pad.style.height = size+'px';
      unit=size/4;
      cx=w/4;
      cy=size/2+24;
      const grid = seq(5,i=>{
        const t = (i-2)*unit;
        return line(cx+t,cy-size/2,cx+t,cy+size/2,axis,1,i===2?'':'opacity=".32"') +
          line(cx-size/2,cy+t,cx+size/2,cy+t,axis,1,i===2?'':'opacity=".32"');
      });
      fig.frame(w,size+71,
        dot(cx,cy,size*.48,curve,'opacity=".07"')+dot(cx,cy,unit,curve,'opacity=".08"')+grid+
        `<ellipse cx="${cx}" cy="${cy}" rx="${1.6*unit}" ry="${1.45*unit}" stroke="${curve}" stroke-width="1.5" ${dashed}/>`+
        label(cx+1,16,'z₂')+label(cx+size/2+5,cy+4,'z₁','start')+
        `<g data-location>${dot(0,0,10,accent,'opacity=".2"')}${dot(0,0,6,accent,halo)}</g>`+
        `<g data-portrait transform="translate(${w*.75} ${cy}) scale(${size/200})"></g>`+
        label(cx,size+53,'Latent code','middle','em')+label(w*.75,size+53,'Decoder mean','middle','em'));
      update();
    });
    function move(event) {
      const point = new DOMPoint(event.clientX,event.clientY).matrixTransform(fig.svg.getScreenCTM().inverse());
      a.value = (point.x-cx)/unit;
      b.value = (cy-point.y)/unit;
      update();
    }
    pad.onpointerdown = e=>{
      fig.pause();
      pad.setPointerCapture(e.pointerId);
      move(e);
    };
    pad.onpointermove = e=>{ if(pad.hasPointerCapture(e.pointerId)) move(e); };
    fig.animate(time=>{
      a.value=1.6*Math.cos(time*.62);
      b.value=1.45*Math.sin(time*.62);
      update();
    });
  }

  // The second lecture reuses the same SVG primitives, controls and motion rules.
  if (document.getElementById('same-elbo')) {
    window.lecturePlots = {setup, curve, accent, axis, ink, paper, seq, fmt, line, dot,
      path, label, bar, dashed, halo, round, normal};
    return;
  }
  inverseSampling();
  decoderNoise();
  logBias();
  importanceWeights();
  if (document.getElementById('posterior-roles')) posteriorRoles();
  elboGap();
  fixedNoise();
  latentFaces();
})();

