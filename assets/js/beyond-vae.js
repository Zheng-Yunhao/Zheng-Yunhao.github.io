// Experiments for Beyond the VAE. All chart values are computed locally.
(() => {
  'use strict';
  const {setup, curve, accent, axis, ink, paper, seq, fmt, line, dot,
    path, label, bar, dashed, halo, round, normal} = window.lecturePlots;
  const pi = Math.PI;
  const point = (x,y) => round(x)+' '+round(y);
  const trace = (n,f) => seq(n+1,i=>(i?'L':'M')+f(i/n));
  const normalKernel = x => Math.exp(-.5*x*x);
  const clamp = (x,a,b) => Math.min(b,Math.max(a,x));
  const key = (x,y,text,color,pattern='') =>
    line(x,y-4,x+16,y-4,color,2.5,pattern)+label(x+22,y,text,'start');

  function binaryChannel() {
    const fig=setup('same-elbo','Increasing the chance of a flip takes information away from the code. Rate plus distortion is always log two.');
    const error=fig.slider('Flip probability',0,.5,.01,.12);
    function face(x,y,happy) {
      return `<g transform="translate(${x} ${y})">
        <circle r="22" fill="${paper}" stroke="${axis}"/>
        <path d="M-14 16 Q0 5 14 16 Q0 27 -14 16" fill="${curve}" opacity=".72"/>
        <rect x="-4" y="5" width="8" height="9" rx="4" fill="#dfab8c"/>
        <ellipse cy="-2" rx="11" ry="13" fill="#f0c4a3"/>
        <path d="M-11 0 Q-16 -14 -3 -16 Q11 -20 12 -3 L11 1 L6 -10 Q2 -6 -9 -6Z" fill="#29435e"/>
        ${dot(-4,-1,1.1,'#243c56')+dot(4,-1,1.1,'#243c56')}
        ${path(happy?'M-4 3Q0 8 4 3':'M-3 5Q0 4 3 5','#9f5446',1.5)}</g>`;
    }
    let phase=.36;
    function move() {
      fig.svg.querySelectorAll('[data-route]').forEach(node=>{
        const [dx,dy]=node.dataset.route.split(',').map(Number);
        node.setAttribute('transform',`translate(${phase*dx} ${phase*dy})`);
      });
    }
    fig.start(w=>{
      const p=error.value;
      const D=p ? -p*Math.log(p)-(1-p)*Math.log(1-p) : 0;
      const R=Math.LN2-D;
      const dx=w-148;
      const mid=20+(w-40)*R/Math.LN2;
      let chart=label(46,22,'Portrait','middle','em')+label(w-46,22,'Code','middle','em');
      for (const i of [0,1]) {
        const y=58+63*i;
        chart+=face(46,y,!i)+dot(w-46,y,19,paper,`stroke="${axis}"`)+label(w-46,y+5,i,'middle','em');
        for(const j of [0,1]) {
          const prob=i===j?1-p:p,dy=(j-i)*63,c=i===j?curve:accent;
          if (prob>0) chart+=line(74,y,w-74,y+dy,c,1+7*prob,`opacity="${.27+.49*prob}"`)+
            dot(74,y,2+3*prob,c,`data-route="${dx},${dy}"`);
        }
      }
      chart+=bar(20,167,mid-20,11,curve)+bar(mid,167,w-20-mid,11,accent)+
        key(20,200,'Rate',curve)+key(w-106,200,'Distortion',accent);
      fig.frame(w,209,chart);
      fig.stats(['Rate',fmt(R,3)],['Distortion',fmt(D,3)],['ELBO','−0.693']);
      move();
    });
    fig.animate(t=>{phase=(.36+t/2.9)%1; move();});
  }

  function ratePrice() {
    const fig=setup('rate-price','The best rate is half the log of four divided by beta, clipped below at zero.');
    const beta=fig.slider('Price β',.1,6,.1,1,1);
    fig.button('β = 4',()=>{beta.value=4;fig.render()});
    fig.start(w=>{
      const b=beta.value, r=Math.max(0,Math.log(4/b)/2), d=2*Math.exp(-2*r);
      const x=t=>32+(w-55)*t/2, y=t=>191-74*t;
      const start=Math.max(0,r-(2.2-d)/b),end=Math.min(2,r+d/b);
      fig.frame(w,235,
        key(32,21,'Distortion',curve)+key(w-117,21,'Equal cost',accent,dashed)+
        seq(3,i=>line(x(0),y(i),x(2),y(i),axis,1,'opacity=".42"')+
          label(18,y(i)+5,i)+label(x(i),211,i))+
        line(x(0),y(0),x(0),y(2))+label(w/2,228,'Rate (nats)')+
        path(trace(110,t=>point(x(2*t),y(2*Math.exp(-4*t)))),curve,2.6)+
        line(x(r),y(d),x(r),y(0),axis,1.5,dashed)+
        line(x(start),y(d+b*(r-start)),x(end),y(d+b*(r-end)),accent,2.3,dashed)+
        dot(x(r),y(d),6,ink,halo));
      fig.stats(['Best rate',fmt(r,3)],['Distortion',fmt(d,3)],['Cost',fmt(d+b*r,3)]);
    });
  }

  function importanceBound() {
    const fig=setup('importance-bound','Exact IWAE bound for a binary distribution of weights and the observed log weight average in a single batch.');
    const count=fig.slider('Proposals K',1,64,1,8,0);
    const draws=()=>Array.from({length:64},()=>Math.random()<.1?1:0);
    let batch=draws();
    fig.button('Resample',()=>{batch=draws();fig.render()});
    const bound=Array.from({length:64},(_,i)=>{
      const k=i+1;
      let prob=.9**k, value=0;
      for(let j=0;j<=k;j++){
        value+=prob*Math.log(.2+8*j/k);
        prob*=(k-j)/((j+1)*9);
      }
      return value;
    });
    fig.start(w=>{
      const k=count.value,hits=batch.slice(0,k).reduce((a,b)=>a+b,0);
      const estimate=Math.log(.2+8*hits/k);
      const x=n=>38+(w-63)*(n-1)/63,y=v=>135-v*42;
      fig.frame(w,245,
        key(37,22,'Expected bound',curve)+dot(w-83,18,4,accent)+label(w-74,22,'Batch','start')+
        [-2,-1,0,1,2].map(v=>label(24,y(v)+4,fmt(v,0),'end')+
          line(34,y(v),w-18,y(v),axis,1,v===0?dashed:'opacity=".33"')).join('')+
        [1,16,32,48,64].map(n=>label(x(n),238,n)).join('')+
        label(w-18,y(0)-8,'Log evidence','end')+
        path(trace(63,t=>{const i=Math.round(t*63);return point(x(i+1),y(bound[i]))}),curve,2.6)+
        line(x(k),y(bound[k-1]),x(k),y(estimate),ink,1.4,dashed)+
        dot(x(k),y(bound[k-1]),5.5,curve,halo)+dot(x(k),y(estimate),5.5,accent,halo));
      fig.stats(['Rare hits',hits+' / '+k],['Batch',fmt(estimate,3)],['Bound',fmt(bound[k-1],3)]);
    });
  }

  function flowGrid() {
    const fig=setup('flow-grid','A triangular transformation of a Gaussian cloud bends each vertical strip and rescales it. Its determinant is the vertical scale.');
    const bend=fig.slider('Bend a',-1,1,.01,.48);
    const scale=fig.slider('Vertical scale s',.25,1.5,.05,1);
    const cloud=Array.from({length:180},()=>[normal(),normal()]);
    fig.start(w=>{
      const h=Math.min(316,w*.84),u=Math.min((w-35)/5,90),v=(h-32)/8.5;
      const pos=(a,b)=>[w/2+u*a,h/2-v*(bend.value*(a*a-1)+scale.value*b)];
      let g=seq(9,i=>{
        const n=(i-4)/2;
        return line(...pos(n,-2),...pos(n,2),axis,1,'opacity=".70"')+
          path(trace(54,t=>point(...pos(t*4-2,n))),i===4?accent:axis,i===4?2:1);
      });
      g+=seq(cloud.length,i=>dot(...pos(...cloud[i]),2.5,curve,'opacity=".68"'));
      fig.frame(w,h,g);
      fig.stats(['Area multiplier',fmt(scale.value)+'×'],['Density multiplier',fmt(1/scale.value)+'×']);
    });
    fig.animate(t=>{
      const next=roundBend(.75*Math.sin(t*.74+.695));
      if(next!==bend.value){bend.value=next;fig.render();}
    });
    function roundBend(value){return Math.round(100*value)/100;}
  }

  function ladderFusion() {
    const fig=setup('ladder-fusion','A Gaussian prior with mean −1 and a Gaussian evidence factor at +1 give a precision-weighted conditional mean.');
    const prior=fig.slider('Prior standard deviation',.4,2,.05,1);
    const evidence=fig.slider('Evidence standard deviation',.4,2,.05,.65);
    fig.start(w=>{
      const p=1/prior.value**2, e=1/evidence.value**2;
      const mean=(e-p)/(p+e),sd=1/Math.sqrt(p+e);
      const x=z=>21+(w-42)*(z+5)/10;
      const pdf=(m,s,c,style='')=>{
        const d=trace(160,t=>point(x(10*t-5),195-144*sd/s*normalKernel((10*t-5-m)/s)));
        return path(d,c,s===sd?2.8:2,style);
      };
      fig.frame(w,224,
        key(14,22,'Prior',curve,dashed)+key(w*.32,22,'Evidence',accent)+key(w-100,22,'Combined',ink)+
        line(18,195,w-18,195)+seq(5,i=>label(x(2*i-4),214,fmt(2*i-4,0)))+
        line(x(mean),51,x(mean),195,axis,1,dashed)+
        pdf(-1,prior.value,curve,dashed)+pdf(1,evidence.value,accent)+pdf(mean,sd,ink)+
        dot(x(mean),51,4,ink,halo));
      fig.stats(['Combined mean',fmt(mean)],['Standard deviation',fmt(sd)]);
    });
  }

  function mismatch() {
    const fig=setup('prior-mismatch','Training codes follow two equally likely unit normal distributions centered at −3 and 3. Compare central mass under a fitted mixture.');
    const a=fig.slider('Distance from zero',0,4,.05,0);
    fig.button('Match codes',()=>{a.value=3;fig.render()});
    const density=(z,m)=>(normalKernel(z-m)+normalKernel(z+m))/(2*Math.sqrt(2*pi));
    function central(m){
      let prob=0;
      for(let i=0;i<400;i++)prob+=density(-1+(i+.5)/200,m)/200;
      return fmt(prob*100,1)+'%';
    }
    fig.start(w=>{
      const x=z=>18+(w-36)*(z+7)/14;
      function graph(m,c,style='') {
        return path(trace(200,t=>point(x(t*14-7),193-370*density(t*14-7,m))),c,2.6,style);
      }
      fig.frame(w,224,
        key(17,23,'Training codes',accent,dashed)+key(w-136,23,'Sampling prior',curve)+
        bar(x(-1),39,x(1)-x(-1),154,curve,.13)+
        line(18,193,w-18,193)+[-6,-3,-1,1,3,6].map(n=>label(x(n),212,fmt(n,0))).join('')+
        graph(a.value,curve)+graph(3,accent,dashed));
      fig.stats(['Training in band',central(3)],['Prior in band',central(a.value)]);
    });
  }


  // Clip the square against the perpendicular bisector for every other entry.
  function cell(center,entries){
    let polygon=[[-1,-1],[1,-1],[1,1],[-1,1]];
    for(const other of entries){
      if(other===center) continue;
      const side=([x,y])=>(x-center[0])**2+(y-center[1])**2-(x-other[0])**2-(y-other[1])**2;
      const clipped=[];
      polygon.forEach((a,i)=>{
        const b=polygon[(i+1)%polygon.length];
        const sa=side(a),sb=side(b);
        if(sa<=0)clipped.push(a);
        if((sa<=0)!==(sb<=0)){
          const t=sa/(sa-sb);
          clipped.push(a.map((v,j)=>v+t*(b[j]-v)));
        }
      });
      polygon=clipped;
    }
    return polygon;
  }

  function quantize() {
    const fig=setup('quantize','Nearest-neighbor quantization in two dimensions. The selected entry changes only at a boundary between cells.');
    const a=fig.slider('Horizontal coordinate',-1,1,.01,.34);
    const b=fig.slider('Vertical coordinate',-1,1,.01,.25);
    const entries=[[-.67,.51],[-.02,.68],[.67,.48],[-.35,.03],[.18,-.04],[-.64,-.62],[-.03,-.61],[.66,-.51]];
    const cells=entries.map(center=>cell(center,entries));
    const pad=document.createElement('div');
    pad.setAttribute('data-pad','');
    fig.svg.after(pad);
    fig.start(w=>{
      const side=Math.min(w-32,300);
      pad.style.width=pad.style.height=side+'px';
      const coord=([x,y])=>[w/2+x*side/2,15+(1-y)*side/2];
      const dist=entries.map(([x,y])=>(a.value-x)**2+(b.value-y)**2);
      const k=dist.indexOf(Math.min(...dist));
      const current=coord([a.value,b.value]);
      const plot=seq(entries.length,i=>path('M'+cells[i].map(pair=>point(...coord(pair))).join(' L')+'Z',
        axis,1.1,`fill="${curve}" fill-opacity="${k===i ? .22 : .025}"`))+
        line(...current,...coord(entries[k]),ink,2,dashed)+
        seq(entries.length,i=>{
          const [x,y]=coord(entries[i]);
          return dot(x,y,6,i===k?accent:curve,halo)+label(x+10,y-8,i+1,'start','em');
        })+
        dot(...current,7,ink,halo)+dot(...current,2,paper);
      fig.frame(w,side+53,plot+
        dot(w/2-91,side+36,5,ink)+label(w/2-80,side+40,'Input','start')+
        dot(w/2-15,side+36,5,accent)+label(w/2-4,side+40,'Chosen code','start'));
      const [x,y]=entries[k];
      fig.stats(['Index',k+1],['Decoder input',`(${fmt(x)}, ${fmt(y)})`],['Squared distance',fmt(dist[k],3)]);
    });
    function move(event){
      const box=pad.getBoundingClientRect();
      a.value=2*(event.clientX-box.left)/box.width-1;
      b.value=1-2*(event.clientY-box.top)/box.height;
      fig.render();
    }
    pad.onpointerdown=e=>{
      fig.pause();
      pad.setPointerCapture(e.pointerId);
      move(e);
    };
    pad.onpointermove=e=>{if(pad.hasPointerCapture(e.pointerId))move(e)};
    fig.animate(t=>{
      a.value=.82*Math.sin(.74*t+.43);
      b.value=.77*Math.sin(1.19*t+.33);
      fig.render();
    });
  }

  function textureAverage() {
    const fig=setup('texture-average','Opposite alternating black and white stripes have a flat gray mean. The best mean squared error is 0.25 per pixel at equal mixing.');
    const mix=fig.slider('Weight on texture B',0,1,.01,.5);
    fig.button('Use mean',()=>{mix.value=.5;fig.render()});
    fig.start(w=>{
      const width=Math.min((w-50)/3,174);
      const height=Math.min(138,width*.88);
      const delta=w/3;
      const palette=t=>`rgb(${Math.round(255*t)},${Math.round(255*t)},${Math.round(255*t)})`;
      const tiles=seq(3,i=>{
        const mid=(i+.5)*delta;
        const t=[0,mix.value,1][i];
        const strips=seq(16,j=>bar(mid-width/2+j*width/16,20,width/16,height,palette(j%2?t:1-t)));
        return `<g shape-rendering="crispEdges">${strips}</g>`+
          `<rect x="${mid-width/2}" y="20" width="${width}" height="${height}" stroke="${axis}"/>`+
          label(mid,height+44,['Texture A','Prediction','Texture B'][i],'middle','em');
      });
      fig.frame(w,height+60,tiles);
      const t=mix.value;
      fig.stats(['Expected MSE',fmt((t**2+(1-t)**2)/2,3)],['Contrast',fmt(Math.abs(1-2*t))]);
    });
  }

  function featureAlignment() {
    const fig=setup('feature-alignment','Two perpendicular reference directions compared with two learned directions under a common rotation and a relative angle change.');
    const rotate=fig.slider('Common rotation (°)',-180,180,1,55,0);
    const change=fig.slider('Second vector offset (°)',-90,90,1,0,0);
    fig.button('Reset',()=>{rotate.value=0;change.value=0;fig.render()});
    fig.start(w=>{
      const r=Math.min(90,w/4-17),y=r+16;
      const turn=rotate.value*pi/180,extra=change.value*pi/180;
      const x1=w/4,x2=w*.75;
      function axes(x){
        return dot(x,y,r,'none',`stroke="${axis}"`)+line(x-r,y,x+r,y,axis,1,'opacity=".45"')+
          line(x,y-r,x,y+r,axis,1,'opacity=".45"');
      }
      function vector(x,angle,c,guide=false) {
        const length=r*.86,X=x+length*Math.cos(angle),Y=y-length*Math.sin(angle);
        if(guide) return line(x,y,X,Y,axis,1.8,dashed);
        return line(x,y,X,Y,c,3)+dot(X,Y,5,c,halo);
      }
      fig.frame(w,2*r+65,
        axes(x1)+axes(x2)+vector(x1,0,curve)+vector(x1,pi/2,accent)+
        vector(x2,0,axis,true)+vector(x2,pi/2,axis,true)+
        vector(x2,turn,curve)+vector(x2,turn+pi/2+extra,accent)+
        label(x1,2*r+54,'Reference','middle','em')+
        label(x2,2*r+54,'Learned','middle','em'));
      const penalty=theta=>Math.max(0,.9-Math.cos(theta));
      const pointwise=(penalty(turn)+penalty(turn+extra))/2;
      const pairwise=Math.max(0,Math.abs(Math.sin(extra))-.1)/2;
      fig.stats(['Pointwise loss',fmt(pointwise,3)],['Pairwise loss',fmt(pairwise,3)]);
    });
  }

  function noiseSchedule() {
    const fig=setup('noise-schedule','Increasing token width shifts intermediate training times toward the noise endpoint while keeping zero and one fixed.');
    const channels=fig.slider('Channels per token',16,1024,16,768,0);
    const time=fig.slider('Base time',0,1,.01,.5);
    fig.button('Base width',()=>{channels.value=16;fig.render()});
    fig.start(w=>{
      const x=t=>36+(w-62)*t,y=t=>197-149*t;
      const alpha=Math.sqrt(channels.value/16);
      const shift=t=>alpha*t/(1+(alpha-1)*t);
      const t=time.value,s=shift(t);
      fig.frame(w,239,
        key(36,22,'Shifted time',curve)+key(w-117,22,'Base time',axis,dashed)+
        seq(3,i=>line(x(0),y(i/2),x(1),y(i/2),axis,1,'opacity=".4"')+
          label(23,y(i/2)+5,i/2,'end')+label(x(i/2),216,i/2))+
        line(x(0),y(0),x(1),y(1),axis,1.8,dashed)+
        path(trace(160,u=>point(x(u),y(shift(u)))),curve,2.6)+
        line(x(t),y(0),x(t),y(s),accent,1.5,dashed)+line(x(0),y(s),x(t),y(s),accent,1.5,dashed)+
        dot(x(t),y(s),6,accent,halo)+label(w/2,233,'Base time'));
      fig.stats(['Entries',(256*channels.value).toLocaleString('en-US')],['Shifted time',fmt(s,3)]);
    });
  }

  binaryChannel();
  ratePrice();
  importanceBound();
  flowGrid();
  ladderFusion();
  mismatch();
  quantize();
  textureAverage();
  featureAlignment();
  noiseSchedule();
})();
