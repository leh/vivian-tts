"""Deutsche Ansagen mit Vivian, offline auf der CPU."""
import argparse
import json
import re
from functools import lru_cache
from pathlib import Path
import time
import wave

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SR, HOP = 24000,300


def default_model():
    folder = Path(__file__).resolve().parent
    for subdir in ('.','hauch/modell','ausbau/pilot'):
        path = folder/subdir/'vivian-int8.npz'
        if path.is_file():
            return path
    raise FileNotFoundError('Keine Vivian-Gewichte gefunden.')


@lru_cache(maxsize=7)
def k_response(n):
    # K-Bewertung für 24 kHz. Die Koeffizienten entsprechen dem Studiomessgerät im Training.
    z = np.exp(-2j*np.pi*np.arange(n//2+1)/n)
    shelf = (1.4882072262438641-2.2484806333108724*z+.9061921336117813*z**2) / (
             1-1.3917702523418953*z+.5376889788866684*z**2)
    hp = .9901252808218954*(1-z)**2 / (1-1.9802015643872017*z+.9802995589003801*z**2)
    return (shelf*hp).astype('complex64')


def loudness(x):
    # Etwas Randstille verhindert zyklisches Übersprechen bei der FFT.
    n = 1 << (len(x)+2047).bit_length()
    y = np.fft.irfft(np.fft.rfft(x,n)*k_response(n),n)[:len(x)]
    block,step = 9600,2400
    times = np.arange(max(1,1+round((len(y)-block)/step)))*step
    running = np.r_[0.,np.cumsum(y*y,dtype='float64')]
    energy = (running[np.minimum(times+block,len(y))]-running[times])/block
    energy = energy[energy>10**((-70+.691)/10)]
    if not len(energy):
        raise ValueError('Keine verwertbare Sprachausgabe')
    return -.691+10*np.log10(energy[energy>energy.mean()*.1].mean())


def pcm(audio):
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError('Ungültige Sprachausgabe')
    x = np.pad(audio,(1800,3900))
    gain = min(10**((-21-loudness(x))/20),.89/np.max(np.abs(x)))
    return np.round(x*gain*32767).astype('<i2').tobytes()


def features(seq, stress, symbols):
    sep = {symbols[p] for p in (',','|','.','?','!') if p in symbols}
    idx = [j for j,t in enumerate(seq) if t not in sep]
    rows = []
    for i,j in enumerate(idx):
        prev = idx[i-1]+1 if i else j
        end = idx[i+1] if i+1<len(idx) else j+1
        left,right = seq[prev:j],seq[j+1:end]
        rows.append([seq[j],stress[j],bool(left),bool(right),symbols[','] in left,
                     symbols[','] in right,symbols['?'] in seq])
    return np.array(rows,dtype='int64')


def silu(x):
    return x/(1+np.exp(-x.clip(-80,80)))


def gelu(x):
    return .5*x*(1+np.tanh(.79788456*x*(1+.044715*x*x)))


@lru_cache(maxsize=2)
def hann(n):
    return np.hanning(n+1)[:-1].astype('float32')


def stft(x,n,hop,rows=None):
    chunks = sliding_window_view(np.pad(x,n//2,mode='reflect'),n)[::hop]
    if rows is not None:
        chunks = chunks[rows]
        chunks *= hann(n)
    else:
        chunks = chunks*hann(n)
    return np.fft.rfft(chunks)


@lru_cache(maxsize=2)
def noise_bank(seed):
    """Die ersten beiden Sätze verwenden reproduzierbare Rauschfolgen, unabhängig vom Text."""
    data = np.random.default_rng(seed).standard_normal(SR*4,dtype='float32')
    return data, stft(data,600,150), stft(data[::-1],150,75)


def excitation(samples,seed):
    if seed not in (19,20) or samples > SR*4 or samples<600:
        noise = np.random.default_rng(seed).standard_normal(samples,dtype='float32')
        return noise,stft(noise,600,150),stft(noise[::-1],150,75)
    data,main,burst = noise_bank(seed)
    noise = data[:samples]
    # Nur die am Satzende gespiegelten Fenster hängen von der genauen Länge ab.
    main = main[:samples//150+1].copy()
    main[-2:] = stft(noise[-600:],600,150,[-2,-1])
    burst = burst[-(samples//75+1):].copy()
    burst[:1] = stft(noise[-150:][::-1],150,75,[0])
    return noise,main,burst


def istft(spec,n,hop):
    win = hann(n)
    chunks = np.fft.irfft(spec,n=n)
    chunks *= win
    output = np.zeros((len(chunks)-1+n//hop,hop),dtype='float32')
    for i in range(n//hop):
        output[i:i+len(chunks)] += chunks[:,i*hop:(i+1)*hop]
    return (output.ravel()[n//2:-n//2] / overlap(len(chunks),n,hop))


@lru_cache(maxsize=12)
def overlap(count,n,hop):
    weights = np.zeros((count-1+n//hop,hop),dtype='float32')
    for i,part in enumerate(hann(n).reshape(-1,hop)):
        weights[i:i+count] += part**2
    return weights.ravel()[n//2:-n//2]


def warp(n,g):
    f = np.linspace(0,12000,n,dtype='float32')
    pos = np.log1p(f/700)/np.log1p(np.float32(12000/700))*(g-1)
    i = np.clip(np.floor(pos).astype(int),0,g-2)
    weights = np.zeros((n,g),dtype='float32')
    weights[np.arange(n),i] = 1-(pos-i)
    weights[np.arange(n),i+1] = pos-i
    return weights


def source(f0):
    # Summiere die Harmonischen analytisch, ohne eine Matrix mit 64 Sinuswellen.
    cycles = f0.astype('float64')*HOP/SR
    start = (np.cumsum(cycles)%1).astype('float32')
    advance = np.r_[cycles[1:],0.].astype('float32')
    p = (np.arange(len(f0)*HOP,dtype='float32')+.5)/HOP-.5
    i = np.floor(p).astype(int).clip(0,len(f0)-1)
    cyc = start[i]+(p-i).clip(0,1).astype('float32')*advance[i]
    count = (np.ceil(11000/np.maximum(f0,1))-1).clip(0,64)
    k = np.repeat(count,HOP)
    voiced = np.repeat(f0>10,HOP).astype('float32')
    angle = np.pi*(cyc-np.round(cyc))
    den = np.sin(angle)
    y = np.sin(k*angle)*np.sin((k+1)*angle)
    np.divide(y,den,where=den!=0,out=y)
    return y*voiced*.1,cyc,voiced


class Vivian:
    def __init__(self,path,*,sentence_pool=None):
        self.sentence_pool = sentence_pool
        self.w = {}
        with np.load(path,allow_pickle=False) as archive:
            self.vocab = json.loads(str(archive['vocab']))
            self.night = str(archive['night']) if 'night' in archive else 'fluestern'
            if self.night not in ('fluestern','hauch'):
                raise ValueError('Unbekannter Nachtmodus')
            for name in archive.files:
                if name in ('vocab','epoch','night') or name.endswith('.scale'):
                    continue
                x = archive[name].astype('float32')
                if x.ndim>1:
                    x *= archive[name+'.scale'].astype('float32')
                self.w[name] = x
        self.main = warp(301,80)
        self.burst = warp(76,24)

    def encode(self,text):
        from vivian_lautung import ansagelaute
        from zahlen import ansagetext
        text = ansagetext(text).replace('!','.')
        if not any(c.isalpha() for c in text):
            raise ValueError('Bitte eine Ansage mit Text angeben.')
        phones,accents = ansagelaute(text)
        unknown = set(phones)-self.vocab.keys()
        if unknown:
            raise ValueError(f'Unbekannte Laute oder Satzzeichen {sorted(unknown)}')
        if not phones or len(phones)>250:
            raise ValueError('Bitte eine kurze Ansage angeben.')
        ids = [self.vocab[p] for p in ['<start>',*phones,'<ende>']]
        return features(ids,[0,*accents,0],self.vocab)

    def linear(self,x,key):
        y = x@self.w[key+'.weight'].T
        y += self.w[key+'.bias']
        return y

    def norm(self,x,key):
        h = x-x.mean(axis=1,keepdims=True)
        h /= np.sqrt((h*h).mean(axis=1,keepdims=True)+1e-5)
        h *= self.w[key+'.weight']
        h += self.w[key+'.bias']
        return h

    def conv(self,x,key,d=1):
        w,b = self.w[key+'.weight'],self.w[key+'.bias']
        n = w.shape[-1]
        if n==1:
            return x@w[:,:,0].T+b
        m = (n//2)*d
        padded = np.zeros((len(x)+2*m,x.shape[1]),dtype=x.dtype)
        padded[m:-m] = x
        if w.shape[1]==1:
            # Kanalweise Faltung ohne einen temporären Tensor der Größe Zeit × Kanäle × 7.
            y = padded[:len(x)]*w[:,0,0]
            for i in range(1,n):
                y += padded[i*d:i*d+len(x)]*w[:,0,i]
            return y+b
        chunks = np.empty((len(x),x.shape[1],n),dtype=x.dtype)
        for i in range(n):
            chunks[:,:,i] = padded[i*d:i*d+len(x)]
        y = chunks.reshape(len(x),-1)@w.reshape(len(w),-1).T
        y += b
        return y

    def layers(self,x,key):
        for i,d in enumerate((1,2,4,1)):
            k = f'{key}.{i}'
            z = self.conv(self.norm(x,k+'.norm'),k+'.conv',d)
            x = x+self.linear(silu(z),k+'.out.2')
        return x

    def acoustic(self,inputs,mode):
        phone = inputs[:,0]
        style = self.w['text.style.weight'][mode]
        h = (self.w['text.phoneme.weight'][phone]+.35*self.w['text.stress.weight'][inputs[:,1]]
             +self.linear(inputs[:,2:].astype('float32'),'text.other')+.4*style)
        h = self.layers(h,'text.text')
        dur = self.linear(silu(self.linear(self.norm(h,'text.dur.0'),'text.dur.1')),'text.dur.3')[:,0]+1.6
        span = np.maximum(np.expm1(dur.clip(0,3.8)),(phone>3).astype('float32'))
        ends = np.round(span.astype('float64').cumsum()).astype(int)
        counts = np.diff(np.r_[0,ends])
        ids = np.repeat(np.arange(len(h)),counts)
        width = counts[ids].astype('float32')
        r = (ends[ids]-np.arange(len(ids))).astype('float32')-.5
        l = width-r
        times = np.stack([l/width-.5,np.log(width)-.5,l.clip(0,8)/8,r.clip(0,8)/8],axis=1)
        y = self.linear(np.concatenate([h[ids]+style*.3,times],axis=1),'text.frame')
        y = self.layers(y,'text.spectral')
        out = self.linear(self.norm(y,'text.out.0'),'text.out.1')
        voiced = (out[:,80]>0)&((mode==0) or self.night=='hauch')
        logf = out[:,81].clip(-2.5,2.5)
        f0 = np.where(voiced,200*np.exp(logf/5),np.float32(0))
        c = np.stack([voiced,voiced*logf,np.full_like(logf,mode)],axis=1)
        z = np.concatenate([out[:,:80],c],axis=1)
        z = silu(self.conv(z,'adapter.net.0'))
        z = silu(self.conv(z,'adapter.net.2'))
        return self.conv(z,'adapter.net.4'),f0

    def audio(self,z,f0,noise,nz,burst):
        # SourceFilterHead2 nach Paradee von Sahil Mahendrakar, Apache-2.0.
        h = self.norm(self.conv(z,'kopf.inp'),'kopf.norm0')
        for i in range(4):
            k = f'kopf.blocks.{i}'
            v = self.norm(self.conv(h,k+'.dw'),k+'.norm')
            h = h+self.w[k+'.gamma']*self.linear(gelu(self.linear(v,k+'.pw1')),k+'.pw2')
        h = self.norm(h,'kopf.norm1')
        o = self.linear(h,'kopf.out').reshape(-1,641)
        o = np.concatenate([o,o[-1:]])
        spectrum = self.spectrum(o,f0,noise,nz)
        y = istft(spectrum,600,150)
        gb = np.exp((self.linear(h,'kopf.out_b').reshape(-1,24)@self.burst.T).clip(max=6))
        burst *= np.concatenate([gb,gb[-1:]])
        return y+istft(burst,150,75)

    def spectrum(self,o,f0,noise,nz):
        coeff = o[:,:-1].reshape(-1,8,80)
        gain = np.exp((coeff[:,3]@self.main.T).clip(max=6))
        if not (f0>10).any():
            return nz*gain
        ex,cyc,uv = source(f0)
        # Auch die Ränder eines Fensters zählen. Das Rauschen bleibt überall erhalten.
        windows = sliding_window_view(np.pad(uv.astype(bool),300,mode='reflect'),600)[::150]
        rows = np.flatnonzero(windows.any(axis=1))
        g = (coeff[rows].reshape(-1,80)@self.main.T).reshape(len(rows),8,301)
        gh = np.exp(g[:,0].clip(max=6))
        modulated = nz[rows]
        base = noise*uv
        for j in (0,2):
            angle = (j+2)*np.pi*cyc
            modulated += g[:,4+j]*stft(base*np.cos(angle),600,150,rows)
            modulated += g[:,5+j]*stft(base*np.sin(angle),600,150,rows)
        u = g[:,1]+1j*g[:,2]
        u /= np.maximum(np.abs(u),1e-4)
        freq = np.maximum(60,f0[np.minimum(rows//2,len(f0)-1)])
        ratio = np.linspace(0,12000,301,dtype='float32')[None]/freq[:,None]
        phase = np.pi*ratio*np.tanh(o[rows,-1:])
        rotation = np.cos(phase)+1j*np.sin(phase)
        harmonic = stft(ex,600,150,rows)*gh*u*rotation
        nz *= gain
        nz[rows] = harmonic+modulated*gain[rows]
        return nz

    def render(self,inputs,whisper=False,seed=19):
        z,f0 = self.acoustic(inputs,int(whisper))
        return self.audio(z,f0,*excitation(len(z)*HOP,seed))

    def say(self,text,night=False):
        from zahlen import ansagetext
        if not isinstance(text,str) or len(text)>1200 or not text.strip():
            raise ValueError('Bitte 1 bis 1200 Zeichen angeben.')
        text = ansagetext(text)
        if len(text)>2400:
            raise ValueError('Ausgeschriebene Ansage zu lang.')
        clauses = re.split(r'(?<=[.!?])\s+|\s*;\s*',text)
        pieces = []
        for clause in clauses:
            if not any(t.isalnum() for t in clause):
                continue
            while len(clause)>148:
                pos = clause.rfind(', ',45,148)
                pos = pos if pos>=0 else clause.rfind(' ',1,148)
                if pos<1:
                    raise ValueError('Zu langes einzelnes Wort.')
                pieces.append(clause[:pos]+'.')
                clause = clause[pos:].lstrip(', ')
            pieces.append(clause if clause.endswith(('.','!','?')) else clause+'.')
        if not pieces:
            raise ValueError('Leerer Ansagetext')
        if len(pieces)>32:
            raise ValueError('Bitte höchstens 32 Sätze pro Ansage senden.')
        # eSpeak bleibt seriell. Nur die unabhängigen Audiosignale dürfen parallel entstehen.
        inputs = [self.encode(t) for t in pieces]
        if len(inputs)==1:
            return self.render(inputs[0],night)
        parts = []
        gap = np.zeros(2640,dtype='float32')
        for i in range(0,len(inputs),2):
            if i:
                parts.append(gap)
            more = i+1<len(inputs)
            task = None
            if more and self.sentence_pool is not None:
                task = self.sentence_pool.submit(self.render,inputs[i+1],night,20+i)
            parts.append(self.render(inputs[i],night,19+i))
            if more:
                parts.append(gap)
                parts.append(task.result() if task else self.render(inputs[i+1],night,20+i))
        return np.concatenate(parts)


def write(path,audio):
    data = pcm(audio)
    with path.open('xb') as f, wave.open(f,'wb') as out:
        out.setparams((1,2,SR,0,'NONE','NONE'))
        out.writeframes(data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('text')
    p.add_argument('-o','--ausgabe',type=Path,required=True)
    p.add_argument('--fluestern','--hauch',action='store_true',help='Nachtmodus des geladenen Modells')
    p.add_argument('--modell',type=Path)
    a = p.parse_args()
    if a.ausgabe.exists() or a.ausgabe.suffix!='.wav' or not a.text.strip():
        p.error('Text und neuen WAV-Dateinamen angeben')
    model = Vivian(a.modell or default_model())
    start = time.perf_counter()
    y = model.say(a.text,a.fluestern)
    print(round(len(y)/SR,2),'s Audio in',round(time.perf_counter()-start,3),'s nach dem Laden')
    write(a.ausgabe,y)
