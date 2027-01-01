"""Yazısı olmayan podcast'leri bulur, yazıya döker ve yalnızca podcast/yazi altına ekler.

Gerekenler: VERITABANI (adres) ve YAZICI_ANAHTARI. Podcast kayıtlarına dokunmaz; kurallar da izin vermez.
"""
import base64, concurrent.futures, json, os, sys, tempfile, time, urllib.error, urllib.request

KOK = os.environ.get('VERITABANI', '').rstrip('/')
SORGU = os.environ.get('SORGU', '')          # yalnızca yerel denemede: ?ns=...
EN_COK = int(os.environ.get('EN_COK', 6))    # bir çalışmada en fazla kaç podcast


def iste(yol, veri=None, yontem='GET'):
    import ssl
    bag = None
    if KOK.startswith('https'):
        try: import truststore; bag = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)   # bilgisayarın kendi sertifikaları
        except ImportError: bag = ssl.create_default_context()
    r = urllib.request.Request(f'{KOK}/podcast{yol}.json{SORGU}', method=yontem,
                               data=None if veri is None else json.dumps(veri, ensure_ascii=False).encode())
    for i in range(4):
        try:
            with urllib.request.urlopen(r, timeout=60, context=bag) as y: return json.loads(y.read() or 'null')
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429: raise
        except urllib.error.URLError:
            if i == 3: raise
        time.sleep(2 ** i)
    raise RuntimeError('veritabanına ulaşılamadı')


def sozluk(x):
    return {str(i): v for i, v in enumerate(x) if v} if isinstance(x, list) else (x or {})


def eksikler():
    meta, var = sozluk(iste('/meta')), sozluk(iste('/yazi'))
    return sorted(((no, m) for no, m in meta.items() if not m.get('ana') and var.get(no, {}).get('id') != m['id']),
                  key=lambda x: x[1]['zaman'])


def main():
    is_ = eksikler()
    print('yeni podcast:', len(is_))
    if not is_ or '--bak' in sys.argv: return 0
    anahtar = os.environ['YAZICI_ANAHTARI']
    import yazi
    modeller, kotu = yazi.yukle(), 0
    for no, m in is_[:EN_COK]:
        try:
            with concurrent.futures.ThreadPoolExecutor(4) as h:
                p = list(h.map(lambda i: iste(f"/medya/{no}/{m['id']}/ses/{i}"), range(m['parca'])))
            if not all(p): raise RuntimeError('ses eksik')
            with tempfile.NamedTemporaryFile(suffix='.mp3') as f:
                f.write(b''.join(base64.b64decode(c) for c in p)); f.flush()
                s = yazi.yaziya_dok(modeller, f.name)
            satir = [{'k': x['k'], 'b': x['b'], 'm': x['m'], **({'z': x['z']} if x['z'] else {})} for x in s['satir']]
            iste('', {f'yazi/{no}': {'id': m['id'], 'kisi': s['kisi'], 'satir': satir}, f'yazar/{no}': anahtar}, 'PATCH')
            print('tamam')                       # kayıtlar herkese açık olabilir: numara, ad ve metin yazdırılmaz
        except Exception as e:
            kotu += 1; print('olmadı:', type(e).__name__, getattr(e, 'code', ''))
    return 1 if kotu else 0


if __name__ == '__main__':
    sys.exit(main())
