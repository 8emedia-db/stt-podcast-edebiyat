"""Podcast seslerini yazıya döker ve konuşanları A, B, C diye ayırır.

Şimdilik yalnızca bir yedek dosyasından okur ve bu bilgisayara yazar; siteye bağlanmaz.
  python yazi.py <yedek.json> <cikti-klasoru> [numara ...]
"""
import base64, collections, json, os, sys, tempfile, time
import numpy as np

BURASI = os.path.dirname(os.path.abspath(__file__))
HZ = 16000
IPUCU = 'Lise öğrencilerinin hazırladığı, Türk edebiyatı ve yazarlar üzerine bir podcast.'
ADLAR = open(f'{BURASI}/ipucu.txt').read().strip()   # yazar ve kitap adları doğru yazılsın diye
ESIK = float(os.environ.get('ESIK', 0.75))   # büyüdükçe daha az konuşan bulunur
UYDURMA = ('altyazı m.k', 'izlediğiniz için teşekkür')   # modelin sondaki sessizlikte uydurduğu cümleler
EN_AZ_SN = 4                                # toplamda bundan az konuşan ayrı kişi sayılmaz


def yukle():
    import sherpa_onnx as so
    from faster_whisper import WhisperModel
    w = WhisperModel('large-v3-turbo', device=os.environ.get('AYGIT', 'cpu'), compute_type=os.environ.get('TUR', 'int8'),
                     cpu_threads=min(8, os.cpu_count() or 4))
    n = min(4, os.cpu_count() or 2)
    ayar = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=f'{BURASI}/model/bolme.onnx'), num_threads=n),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=f'{BURASI}/model/ses.onnx', num_threads=n),
        clustering=so.FastClusteringConfig(num_clusters=-1, threshold=ESIK), min_duration_on=0.3, min_duration_off=0.5)
    return w, so.OfflineSpeakerDiarization(ayar)


def konusanlar(ayirici, ses):
    """[(baş, son, kişi)] döndürür; çok az konuşan kümeleri atar."""
    p = [(s.start, s.end, s.speaker) for s in ayirici.process(ses).sort_by_start_time()]
    top = collections.Counter()
    for a, b, k in p: top[k] += b - a
    kalan = {k for k, t in top.items() if t >= EN_AZ_SN} or set(top)
    return [x for x in p if x[2] in kalan]


def kim(p, a, b):
    """Bu aralıkta en çok konuşan; kimse yoksa en yakındaki."""
    top = collections.Counter()
    for x, y, k in p:
        o = min(b, y) - max(a, x)
        if o > 0: top[k] += o
    if top: return top.most_common(1)[0][0]
    return min(p, key=lambda s: max(s[0] - b, a - s[1]))[2] if p else 0


def baslik_gibi(ks):
    """Ad listesi yüzünden bazen Her Kelime Büyük Harfle Yazılıyor."""
    h = [k.word.strip()[:1] for k in ks]; h = [x for x in h if x.isalpha()]
    return len(h) >= 4 and sum(x.isupper() for x in h) / len(h) > 0.6


def yeniden(w, ses, s):
    """O bölümü ad listesi olmadan bir kez daha yazar; düzelmezse ilk hâli kalır."""
    a, b = max(0, s.start - 0.2), s.end + 0.2
    p, _ = w.transcribe(ses[int(a * HZ):int(b * HZ)], language='tr', beam_size=5, word_timestamps=True,
                        initial_prompt=IPUCU, condition_on_previous_text=False)
    ks = [k for x in p for k in x.words]
    if not ks or baslik_gibi(ks) or not 0.7 < len(ks) / len(s.words) < 1.4: return s.words
    for k in ks: k.start += a; k.end += a
    return ks


def yaziya_dok(modeller, mp3):
    from faster_whisper import decode_audio
    w, ayirici = modeller
    ses = decode_audio(mp3, sampling_rate=HZ)
    parcalar, _ = w.transcribe(ses, language='tr', beam_size=5, word_timestamps=True, vad_filter=True,
                               initial_prompt=IPUCU, hotwords=ADLAR, condition_on_previous_text=False)
    kelime = []
    for s in parcalar:
        if baslik_gibi(s.words): kelime += yeniden(w, ses, s)
        else: kelime += s.words
    p = konusanlar(ayirici, ses)
    # Konuşan cümle bazında seçilir; kelime kelime seçilince harfler cümle ortasında zıplıyor.
    cumle, c = [], []
    for i, k in enumerate(kelime):
        c.append(k)
        son = i == len(kelime) - 1
        uzun = len(c) >= 70 or (len(c) >= 45 and k.word.rstrip()[-1:] == ',')   # noktasız konuşmada satır sonsuza uzamasın
        if son or uzun or k.word.rstrip()[-1:] in '.?!…' or kelime[i + 1].start - k.end > 1.0:
            cumle.append(c); c = []
    def gercek(c):
        a, b = c[0].start, c[-1].end
        if p and not any(min(b, y) - max(a, x) > 0 for x, y, _ in p): return False
        return not (c is cumle[-1] and ''.join(x.word for x in c).strip().lower().startswith(UYDURMA))
    cumle = [c for c in list(cumle) if gercek(c)]
    def zaman(c, bas):
        """Boşlukla ayrılan her kelimenin başladığı an, satır başından itibaren 0,1 saniyeyle."""
        z = []
        for i, x in enumerate(c):
            for j, _ in enumerate(x.word.split()):
                if i == 0 or j or x.word[:1].isspace(): z.append(max(0, round((x.start - bas) * 10)))
        return z
    satir, harf = [], {}
    for c in cumle:
        k = kim(p, c[0].start, c[-1].end)
        h = harf.setdefault(k, chr(65 + len(harf)))
        m = ''.join(x.word for x in c).strip()
        if satir and satir[-1]['k'] == h and c[0].start - satir[-1]['s'] < 1.5 and len(satir[-1]['m']) < 220:
            satir[-1]['m'] += ' ' + m; satir[-1]['z'] += zaman(c, satir[-1]['b']); satir[-1]['s'] = round(c[-1].end, 1)
        else:
            satir.append({'k': h, 'b': round(c[0].start, 1), 's': round(c[-1].end, 1), 'm': m, 'z': zaman(c, c[0].start)})
    for x in satir:
        if len(x['z']) != len(x['m'].split()): x['z'] = []   # sayılar tutmazsa yalnızca satır vurgulanır
        x['z'] = ','.join(map(str, x['z']))
    guven = sum(k.probability for k in kelime) / max(1, len(kelime))
    return {'kisi': len(harf), 'guven': round(guven, 3), 'satir': satir}


def sirali(x):
    return x if isinstance(x, list) else [x[k] for k in sorted(x, key=int)]


if __name__ == '__main__':
    yedek, cikti, secim = sys.argv[1], sys.argv[2], sys.argv[3:]
    p = json.load(open(yedek))['podcast']; os.makedirs(cikti, exist_ok=True)
    modeller = yukle()
    for no, m in sorted(p['meta'].items()):
        if m.get('ana') or (secim and no not in secim): continue
        t = time.time()
        with tempfile.NamedTemporaryFile(suffix='.mp3') as f:
            f.write(b''.join(base64.b64decode(c) for c in sirali(p['medya'][no][m['id']]['ses']))); f.flush()
            s = yaziya_dok(modeller, f.name)
        s['id'] = m['id']
        json.dump(s, open(f'{cikti}/{no}.json', 'w'), ensure_ascii=False, indent=1)
        print(no, 'kisi', s['kisi'], 'guven', s['guven'], f"{m['sure']:.0f} sn ses, {time.time()-t:.0f} sn surdu", flush=True)
