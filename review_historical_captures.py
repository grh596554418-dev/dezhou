from pathlib import Path
import zipfile, struct, zlib, io
from PIL import Image, ImageDraw

SESSIONS=('20261129_005328','20261129_013146','20261128_021127')

def read_frames(session):
    path=Path.home()/'Desktop'/(session+'.zip')
    first=path.with_suffix('.z01')
    with zipfile.ZipFile(path) as z:
        if first.exists():
            blobs=[first.read_bytes(),path.read_bytes()]
            joined=b''.join(blobs)
        names=[]
        data=[]
        for info in z.infolist():
            if not info.filename.lower().endswith('.jpg'):
                continue
            names.append(Path(info.filename).stem)
            if first.exists():
                offset=info.header_offset+(len(blobs[0]) if info.volume else 0)
                assert joined[offset:offset+4]==b'PK\x03\x04',(info.volume,offset)
                name_size,extra_size=struct.unpack_from('<HH',joined,offset+26)
                start=offset+30+name_size+extra_size
                compressed=joined[start:start+info.compress_size]
                frame=zlib.decompress(compressed,-15) if info.compress_type==8 else compressed
                assert zlib.crc32(frame)==info.CRC and len(frame)==info.file_size
            else:
                frame=z.read(info)
            data.append(frame)
    return names,data

def contact(session, names, data, groups, size):
    width,height=size
    cols=8
    for num,indices in enumerate(groups):
        out=Image.new('RGB',(cols*width,((len(indices)+cols-1)//cols)*(height+18)),'white')
        draw=ImageDraw.Draw(out)
        for j,i in enumerate(indices):
            im=Image.open(io.BytesIO(data[i])).crop((0,75,557,820)).resize(size)
            x=j%cols*width
            y=j//cols*(height+18)
            out.paste(im,(x,y))
            draw.text((x,y+height),f'{i} {names[i]}',fill='black')
        out.save(f'{session}_review{num}.jpg')

if __name__=='__main__':
    for session in SESSIONS:
        names,data=read_frames(session)
        print(session,len(names),names[0],names[-1])
        indices=list(range(0,len(data),5))
        if indices[-1]!=len(data)-1:
            indices.append(len(data)-1)
        contact(session,names,data,[indices],(155,193))
