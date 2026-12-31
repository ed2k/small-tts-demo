import { EQ, P, RULES, V, WORDS } from './frontend';
import { formatPythonAssignment, packWeights } from './rans';
import type { ModelWeights } from './types';

/**
 * Generates a complete standalone single-file HTML/JavaScript TTS app embedding the active weights.
 */
export function buildStandaloneHtml(weights: ModelWeights, label: string): string {
  const packed = packWeights(weights);
  const embedded = JSON.stringify({
    P,
    V,
    EQ,
    words: WORDS,
    rules: RULES,
    data: packed.data,
    freq: packed.freq,
  });

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>small-tts (${label})</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; max-width: 640px; margin: 48px auto; padding: 0 20px; background: #f6f8f9; color: #0f172a; }
  h1 { font-size: 20px; margin: 0 0 6px; }
  p { font-size: 13px; color: #475569; margin: 0 0 20px; }
  textarea { width: 100%; box-sizing: border-box; height: 110px; padding: 12px; font-size: 15px; border: 1px solid #cbd5e1; border-radius: 6px; background: #fff; }
  .row { display: flex; gap: 10px; margin-top: 12px; align-items: center; }
  button { padding: 9px 18px; border: 1px solid #0b6e99; background: #0b6e99; color: #fff; border-radius: 6px; font-size: 14px; font-weight: 500; cursor: pointer; }
  button.sec { background: #fff; color: #0f172a; border-color: #cbd5e1; }
  #info { font-family: ui-monospace, monospace; font-size: 12px; color: #475569; margin-left: auto; }
  audio { width: 100%; margin-top: 16px; }
</style>
</head>
<body>
<h1>small-tts — offline browser build</h1>
<p>Voice: ${label} · 15,178 integer weights (${packed.byteLength.toLocaleString()} bytes rANS) · 16 kHz mono PCM · zero dependencies.</p>
<textarea id="txt">The rain has stopped, and the sun is coming out again.</textarea>
<div class="row">
  <button id="speak">Speak</button>
  <button id="dl" class="sec">Download WAV</button>
  <span id="info"></span>
</div>
<audio id="player" controls></audio>
<script>
const MODEL = ${embedded};
const { P, V, EQ, words, rules } = MODEL;
const PID = new Map([...P].map((c, i) => [c, i]));
const VSET = new Set([...V]);
const SECOND = new Set("computer about before hello believe remember behind connection without today together tomorrow tonight example around because begin repeat above".split(" "));
const WEAK = new Set("a an the of and or to as is it on at in with for by are has that can will was from be do could would should were".split(" "));
const DIGITS = "zero one two three four five six seven eight nine".split(" ");

function unpack(data, freq) {
  const lv = new Int8Array(4096), ln = new Int32Array(4096), ls = new Int32Array(4096);
  let cur = 0;
  for (let i = 0; i < 63; i++) {
    const n = freq[i], st = cur;
    for (let k = 0; k < n; k++) { lv[cur] = i - 31; ln[cur] = n; ls[cur] = st; cur++; }
  }
  let state = 0n, pos = 0;
  const mat = (r, c) => {
    const out = new Int8Array(r * c);
    for (let i = 0; i < out.length; i++) {
      while (state < 16777216n) {
        const ch = data.charCodeAt(pos++);
        state = state * 92n + BigInt(ch - 33 - (ch > 34 ? 1 : 0) - (ch > 92 ? 1 : 0));
      }
      const blk = state / 4096n, off = Number(state % 4096n);
      state = blk * BigInt(ln[off]) + BigInt(off - ls[off]);
      out[i] = lv[off];
    }
    return out;
  };
  return { A: mat(210, 44), U: mat(40, 44), O: mat(41, 40), H: mat(141, 18) };
}

function readWord(w) {
  if (Object.prototype.hasOwnProperty.call(words, w)) return words[w];
  if (w.endsWith("s") && (Object.prototype.hasOwnProperty.call(words, w.slice(0,-1)) || (w.length > 4 && (w.endsWith("es") || w.endsWith("ings")) && !/(ches|shes|xes|sses|zes)$/.test(w)))) {
    const p = readWord(w.slice(0, -1)), last = p.slice(-1);
    return p + ("ptkfT".includes(last) ? "s" : "szSZBC".includes(last) ? "Iz" : "z");
  }
  if (w.length > 4 && w.endsWith("ing")) {
    const r = w.slice(0, -3);
    if (Object.prototype.hasOwnProperty.call(words, r) || r.endsWith("y")) return readWord(r) + "IN";
    if (Object.prototype.hasOwnProperty.call(words, r + "e") || (r.length >= 2 && "vnz".includes(r.at(-1)) && "io".includes(r.at(-2)))) return readWord(r + "e") + "IN";
  }
  if (w.length > 4 && w.endsWith("ed") && !"aeiouy".includes(w.at(-3))) {
    const r = w.slice(0, -2), p = readWord(Object.prototype.hasOwnProperty.call(words, r + "e") ? r + "e" : r), last = p.slice(-1);
    return p + ("td".includes(last) ? "Id" : "pkfsSTB".includes(last) ? "t" : "d");
  }
  let out = "", rem = w + "_";
  while (rem.length > 1) {
    const [a, b, c, d] = rem + "   ";
    let n = 1;
    for (const k of [4, 3, 2]) if (Object.prototype.hasOwnProperty.call(rules, rem.slice(0, k))) { n = k; break; }
    const prev = out.slice(-1), seen = [...out].some(ch => VSET.has(ch));
    let p = "";
    if (n > 1) p = rules[rem.slice(0, n)];
    else if ("aeiou".includes(a) && !"aeiouywx".includes(b) && ((c === "e" && "_ds".includes(d)) || (c === "y" && d === "_") || rem.slice(1, 5) === "tion")) p = ["E","i","Y","o","yu"]["aeiou".indexOf(a)];
    else if ("cg".includes(a) && "eiy".includes(b)) p = a === "c" ? "s" : "C";
    else if (a === "e" && "sd".includes(b) && c === "_" && seen) p = (b === "s" ? "szSBCZ" : "td").includes(prev) ? "I" : "";
    else if (rem === "s_" && (V + "ndgbvylmrN").includes(prev)) p = "z";
    else if (a === "y" && !"aeiou_".includes(b)) p = "I";
    else if (rem === "y_") p = seen ? "i" : "Y";
    else if (rem === "le_" && !(V + "y").includes(prev)) p = "@l";
    else { p = Object.prototype.hasOwnProperty.call(rules, a) ? rules[a] : a; if (a === b) n++; }
    out += p; rem = rem.slice(n);
  }
  return out;
}

function splitPhrases(text) {
  const out = [], s = text.toLowerCase().trim() + ".";
  let ws = [], w = "";
  for (const c of s) {
    if (c >= "a" && c <= "z") w += c;
    else if (c !== "'" && c !== "\\u2019") {
      if (w) { for (let k = 0; k < w.length; k += 80) ws.push(w.slice(k, k + 80)); w = ""; }
      if (c >= "0" && c <= "9") ws.push(DIGITS[+c]);
      if (ws.length && (".,!?;:\\n".includes(c) || ws.length > 28)) { out.push([ws, c]); ws = []; }
    }
  }
  return out;
}

const W = unpack(MODEL.data, MODEL.freq);
const tanh = x => x > 20 ? 1 : x < -20 ? -1 : 2 / (1 + Math.exp(-2 * x)) - 1;
const REV = Array.from({ length: 256 }, (_, i) => { let r = 0; for (let b = 0; b < 8; b++) r = (r << 1) | ((i >> b) & 1); return r; });
const TW = [1,2,4,8,16,32,64,128].map(n => Array.from({ length: n }, (_, i) => [Math.cos(i*Math.PI/n), Math.sin(i*Math.PI/n)]));
const WIN = Float64Array.from({ length: 256 }, (_, i) => Math.sin(i * Math.PI / 256));
const EDGES = [...Array.from({length:33},(_,i)=>i*100),3500,3800,4150,4600,5200,5900,6700,7600,8000];
const BINS = []; { let i = 0; for (let j = 0; j < 129; j++) { const f = 16000*j/256; while (EDGES[i+1] < f) i++; const a = (f-EDGES[i])/(EDGES[i+1]-EDGES[i]); BINS.push([i,1-a,a,0.998-Math.min(0.31,0.3*(f/3500)**2)-0.54*Math.min(1,(f/4800)**2)]); } }

function fft(re, im) {
  const r = new Float64Array(256), m = new Float64Array(256);
  for (let i = 0; i < 256; i++) { r[i] = re[REV[i]]; m[i] = im[REV[i]]; }
  for (const roots of TW) {
    const n = roots.length;
    for (let j = 0; j < 256; j += 2*n) for (let i = 0; i < n; i++) {
      const a = j+i, b = a+n, [wr, wi] = roots[i];
      const tr = wr*r[b] - wi*m[b], ti = wr*m[b] + wi*r[b];
      r[b] = r[a]-tr; m[b] = m[a]-ti; r[a] += tr; m[a] += ti;
    }
  }
  return [r, m];
}

function speakWav(text) {
  const psAll = splitPhrases(text);
  if (!psAll.length) throw new Error("Expected English text or digits.");
  const frames = [], pushPause = n => { for (let k = 0; k < n; k++) frames.push([183, 0, null, 0]); };
  pushPause(20);
  for (const [ws, punc] of psAll) {
    const toks = [];
    ws.forEach((w, j) => {
      const p = readWord(w), vs = [...p].map((c,i)=>VSET.has(c)?i:-1).filter(i=>i>=0);
      let k = vs.find(i=>p[i]!=="@") ?? vs[0] ?? 0;
      if (vs.length > 1 && SECOND.has(w)) k = vs[1];
      const weak = WEAK.has(w) ? 1 : 0;
      [...p].forEach((c,i) => {
        const dist = x => Math.abs(x-i) + (x<i ? 0.3 : 0);
        const stress = Math.abs(k-i)<=2 && p[k]!=="@" && vs.slice(0,4).every(x=>dist(x)>=dist(k));
        toks.push([PID.get(c), (i===0)-0.5, (i+1===p.length)-0.5, stress-0.5, +(j===ws.length-1), weak, +(i===k), j]);
      });
    });
    const spans = [], pitch = [], beats = [], q = +(punc === "?");
    for (let i = 0; i < toks.length; i++) {
      const [c,b,e,s,last,weak,peak,j] = toks[i], l = i?toks[i-1][0]:0, d = toks.length-1-i, r = d?toks[i+1][0]:0;
      const g = [b,e,s,last,weak,peak,+(j===0),i/toks.length-0.5,1/(1+i*0.4),1/(1+d*0.4),+(d<3),q,q/(1+d*0.3),+VSET.has(P[c]),1];
      const h = new Float64Array(18);
      for (let x = 0; x < 18; x++) {
        let sum = W.H[c*18+x] + W.H[(41+l)*18+x] + W.H[(82+r)*18+x];
        for (let k = 0; k < 15; k++) sum += g[k] * W.H[(123+k)*18+x];
        h[x] = tanh(sum / 16);
      }
      let ld = 0, a = 0, u = 0;
      for (let x = 0; x < 18; x++) { ld += h[x]*W.H[138*18+x]; a += h[x]*W.H[139*18+x]; u += h[x]*W.H[140*18+x]; }
      ld /= 16; a /= 16; u /= 16;
      let n = Math.max(7, Math.min(47, Math.round(16*2**(ld/1.7)*(1-0.14*weak)+1.5)));
      if (P[c]==="v") n += 4;
      if (P[c]==="t") n = Math.max(8, Math.round(n*0.77));
      spans.push([l,c,r,b,e,s,n,weak]);
      if (peak && !weak) beats.push([pitch.length+n*0.47, Math.cos(j*1.38*Math.PI/2)]);
      for (let k = 0; k < n; k++) pitch.push(a+(u-a)*((k+0.5)/n-0.26)*2);
    }
    let pt = Float64Array.from(pitch);
    for (let pass = 0; pass < 3; pass++) {
      const nxt = new Float64Array(pt.length);
      for (let j = 0; j < pt.length; j++) { let s = 0; for (let m=-6;m<=6;m++) s += pt[Math.max(0,Math.min(pt.length-1,j+m))]; nxt[j] = s/13; }
      pt = nxt;
    }
    for (const [j,y] of beats) for (let k=Math.max(0,Math.floor(j)-61);k<Math.min(pt.length,Math.floor(j)+62);k++) pt[k] += (0.18+0.41*y)*Math.exp(-(((k-j)/25)**2));
    let i = 0;
    for (const [l,c,r,b,e,s,n,weak] of spans) {
      let g = n/17, j = 0; while (g<0.7){g*=2;j--;} while (g>1.4){g/=2;j++;}
      const d = 0.46*(j+2.88539*(g-1)/(g+1));
      for (let k = 0; k < n; k++) {
        const t = (k+0.5)/n, tt = t*2-1, left = pt.length-i;
        let f = 179+pt[i]*20+4*Math.sin(i*0.036*Math.PI/2)+Math.max(0,1-left/69)**1.6*(punc==="?"?49:punc===","?24:-8);
        const h1 = new Float64Array(44), h2 = new Float64Array(40), out = new Float64Array(41);
        for (let m=0;m<44;m++) h1[m] = tanh((W.A[c*44+m]+W.A[(41+c)*44+m]*tt+W.A[(82+c)*44+m]*tt*tt+W.A[(123+l)*44+m]*(1-tt)**2/4+W.A[(164+r)*44+m]*(1+tt)**2/4+0.65*(b*W.A[205*44+m]+e*W.A[206*44+m]+s*W.A[207*44+m])+d*W.A[208*44+m]+W.A[209*44+m])*2.2/15);
        for (let m=0;m<40;m++) { let sm=0; for (let z=0;z<44;z++) sm+=W.U[m*44+z]*h1[z]; h2[m]=tanh(sm*1.45/15); }
        for (let m=0;m<41;m++) { let sm=0; for (let z=0;z<40;z++) sm+=W.O[m*40+z]*h2[z]; out[m]=sm*1.7/15; }
        const ch = P[c];
        let v = "psSktTfhB".includes(ch)?0:Math.min(1,Math.max(0,(out[0]/7+0.5)*1.14-0.066));
        const raw = Float64Array.from({length:40},(_,m)=>out[m+1]-Math.min((m+1)*0.39+1.75,6.3)+EQ[m]*0.0084);
        const gn = ("ptkdbgfThvD".includes(ch)?0.95:"szSZBC".includes(ch)?0.15:"mnlN".includes(ch)?0.08:0)-0.35*(s<0);
        const x = Float32Array.from({length:40},(_,m)=>{ let sm=0; for (let q=-4;q<=4;q++) sm+=raw[Math.max(0,Math.min(39,m+q))]; return raw[m]+gn+0.235*(raw[m]-sm/9); });
        if ("szS".includes(ch)) for (let m=0;m<40;m++) x[m]+=0.27;
        if (ch==="n"||ch==="m"){v=0.95;for (let m=0;m<40;m++) x[m]+=(m<4?0.32:m>11?0.28:0.45);}
        if (ch==="a") [-0.61,-0.65,-0.02,0.97,1.4,0.86,0.28].forEach((dv,m)=>x[4+m]+=dv);
        if (ch==="e") for (let m=5;m<8;m++) x[m]+=0.23;
        if ("bdg".includes(ch)){const rl=Math.max(-0.5,0.93-8*Math.abs(t-0.78)),[lo,hi]=ch==="d"?[0.51,-0.41]:[-0.47,0.38];for (let m=0;m<40;m++) x[m]+=rl+(m<5?lo:m>11?hi:0);}
        if ("pb".includes(ch)){const bs=Math.max(0,1-5*Math.abs(t-0.68));for (let m=0;m<40;m++) x[m]+=bs*(m>5&&m<14?1.2:m>17?-1:0.38);}
        if ("pk".includes(ch)){const bs=Math.max(-0.65,1.02-8*Math.abs(t-0.68));for (let m=0;m<40;m++) x[m]+=bs;}
        if (ch==="p") for (let m=0;m<40;m++) x[m]+=(m>=3&&m<12?-0.6:0.58);
        if (ch==="v"){const hh=Math.max(0,1-5*(t-0.5)**2);v=Math.min(v,1-0.38*hh);for (let m=0;m<40;m++) x[m]=m<6?x[m]-0.28*hh:Math.max(x[m],-5.2-((m-32)/10)**2+3.8*(hh-1));}
        if ("Ii".includes(ch)) for (let m=0;m<40;m++) x[m]+=(m<5?0.53:m>10?-0.42:-0.3);
        if (ch==="T") for (let m=26;m<40;m++) x[m]+=0.42;
        if (ch==="t"){const gg=Math.max(-5,-27*Math.abs(t-0.57));for (let m=0;m<8;m++)x[m]+=0.3;for (let m=8;m<40;m++)x[m]=Math.min(x[m]+gg*0.18+0.25,-1.72+gg);for (let m=24;m<40;m++)x[m]=Math.max(x[m],gg-1.86-Math.max(0,36-m)*0.07);}
        let ps=0; for (let m=0;m<40;m++) ps+=4**x[m];
        let rms = (Math.sqrt(ps)+0.3)**(-0.15)*(0.87+0.19*Math.sin(i*0.029*Math.PI/2)**2)*(1-0.24*weak+0.094*pt[i]+0.1*s)*(1-0.55*Math.max(0,1-left/32)**2);
        frames.push([Math.min(259,Math.max(117,f)), v, x, rms]); i++;
      }
    }
    pushPause(",;:".includes(punc)?31:57);
  }
  let z=123,phase=0,step=1,wR=new Float64Array(512),wI=new Float64Array(512),wLen=128,y=new Float64Array(256),buf=[],pcm=[];
  for (const fr of frames) {
    buf.push(fr); if (buf.length>4) buf.shift();
    for (let s=0;s<80;s++) {
      z=(z*48271)%2147483647; wR[wLen+s]=0; wI[wLen+s]=(z/1073741824-1)*1.73205;
      phase+=fr[0]/16000;
      if (phase>=step){phase-=step;step=1+0.008*(z/1073741824-1);const t=phase*16000/fr[0],a=Math.sqrt(16000/fr[0])*(0.9+0.2*z/2147483648);wR[wLen+s]+=a*(1-t);wR[wLen+s-1]+=a*t;}
    }
    wLen+=80;
    if (buf.length<3) continue;
    const [,v,x,r] = buf[buf.length-3];
    if (x) {
      const pv=buf[0][2]||x, nx=buf[buf.length-2][2]||x, xb=new Float64Array(42);
      for (let i=0;i<40;i++) xb[i+1]=pv[i]*0.3+x[i]*0.4+nx[i]*0.3; xb[0]=xb[1]-2; xb[41]=xb[40]-1.6;
      const gR=new Float64Array(256),gI=new Float64Array(256);
      for (let j=0;j<129;j++){const [idx,lo,hi]=BINS[j];gR[j]=xb[idx]*lo+xb[idx+1]*hi;if(j>0&&j<128)gR[256-j]=gR[j];}
      const [cR]=fft(gR,gI), eIn=new Float64Array(256);
      eIn[0]=cR[0]/256; for (let m=1;m<128;m++) eIn[m]=cR[m]/128; eIn[128]=cR[128]/256;
      const [eR,eI]=fft(eIn,gI), sR=new Float64Array(256),sI=new Float64Array(256);
      for (let i=0;i<256;i++){sR[i]=WIN[i]*wR[i];sI[i]=WIN[i]*wI[i];}
      const [SR,SI]=fft(sR,sI), bR=new Float64Array(256),bI=new Float64Array(256),vp=v**0.73;
      for (let i=1;i<129;i++){
        const ar=SR[i],ai=SI[i],br=SR[256-i],bi=-SI[256-i],q=BINS[i][3]*vp,sq=Math.sqrt(Math.max(0,q)),sm=Math.sqrt(Math.max(0,1-q));
        const xr=(ar+br)*sq+(ai-bi)*sm,xi=(ai+bi)*sq-(ar-br)*sm,mg=2**eR[i],ph=eI[i]*Math.LN2,mr=mg*Math.cos(ph),mi=mg*Math.sin(ph);
        bR[i]=xr*mr-xi*mi; bI[i]=xr*mi+xi*mr; if(i<128){bR[256-i]=bR[i];bI[256-i]=-bI[i];}
      }
      const [cur]=fft(bR,bI), gn=r*80/65536;
      for (let i=0;i<256;i++) y[i]+=WIN[i]*cur[(256-i)&255]*gn;
    }
    for (let i=0;i<80;i++){let a=y[i]*1.74;a=Math.min(0.995,Math.max(-0.995,a/(1+0.18*a*a)));pcm.push(Math.trunc(a*31700));}
    y.copyWithin(0,80); y.fill(0,176);
    wR.copyWithin(0,80,wLen); wI.copyWithin(0,80,wLen); wLen-=80;
  }
  const ab=new ArrayBuffer(44+pcm.length*2), dv=new DataView(ab), wr=(o,s)=>[...s].forEach((c,i)=>dv.setUint8(o+i,c.charCodeAt(0)));
  wr(0,"RIFF"); dv.setUint32(4,36+pcm.length*2,true); wr(8,"WAVEfmt "); dv.setUint32(16,16,true); dv.setUint16(20,1,true); dv.setUint16(22,1,true);
  dv.setUint32(24,16000,true); dv.setUint32(28,32000,true); dv.setUint16(32,2,true); dv.setUint16(34,16,true); wr(36,"data"); dv.setUint32(40,pcm.length*2,true);
  pcm.forEach((v,i)=>dv.setInt16(44+i*2,v,true));
  return { blob: new Blob([ab],{type:"audio/wav"}), sec: pcm.length/16000 };
}

let lastUrl = null;
function run(play) {
  try {
    const { blob, sec } = speakWav(document.getElementById("txt").value);
    if (lastUrl) URL.revokeObjectURL(lastUrl);
    lastUrl = URL.createObjectURL(blob);
    const p = document.getElementById("player"); p.src = lastUrl;
    document.getElementById("info").textContent = sec.toFixed(2) + " s · 16 kHz";
    if (play) p.play();
    else { const a = document.createElement("a"); a.href = lastUrl; a.download = "small-tts.wav"; a.click(); }
  } catch (e) { document.getElementById("info").textContent = e.message; }
}
document.getElementById("speak").onclick = () => run(true);
document.getElementById("dl").onclick = () => run(false);
</script>
</body>
</html>`;
}

/**
 * Generates an updated Python tts.py containing the active packed weights.
 */
export async function buildPythonScript(weights: ModelWeights): Promise<string> {
  const res = await fetch('/data/tts_template.py');
  if (!res.ok) throw new Error('Could not load tts_template.py');
  const template = await res.text();
  const packed = packWeights(weights);
  const assignment = formatPythonAssignment(packed);

  const replaced = template.replace(
    /A,U,O,H = unpack\([\s\S]*?\n \[[^\]]+\]\)/,
    assignment
  );
  return replaced;
}

export function serializeWeightsJson(weights: ModelWeights, label: string): string {
  const packed = packWeights(weights);
  return JSON.stringify(
    {
      format: 'small-tts-weights-v1',
      label,
      totalWeights: 15178,
      ransByteLength: packed.byteLength,
      ransData: packed.data,
      ransFreq: packed.freq,
    },
    null,
    2
  );
}

export function downloadTextFile(filename: string, content: string, mime = 'text/plain;charset=utf-8'): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadBinaryFile(filename: string, buf: ArrayBuffer, mime = 'audio/wav'): void {
  const blob = new Blob([buf], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
