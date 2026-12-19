"""Resolve a recorded hand on its own clock. No writes or fuzzy player matches."""
from collections import Counter, defaultdict
from contextlib import closing
import os
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata

from ..history.store import connect
from . import archive82


def usable(name):
    """Discard overlays, placeholders and controls before identity resolution."""
    from .identities import _RIBBONS, key
    if not isinstance(name,str) or not name.strip() or name!=name.strip():
        return False
    text = key("".join(name.split()))
    if (text in _RIBBONS or text in {"待确认","待核对","未确认","未知","空座","空位","未识别",
            "等待中","已离座","加入","观战","离开","坐下","占座","休息","买入","等待买入",
            "unknown","pending","null","none","n/a","empty","nan","player","游客","偷偷看牌"}
            or not any(c.isalnum() for c in text)
            or any(unicodedata.category(c) in ("Cc","Cf","Cs") or c=="�" for c in name)):
        return False
    return not re.fullmatch(r"(?:座位|玩家|seat[._#-]?|player[._#-]?|unknown)\d+|\d+号位|"
                            r"(?:弃牌|让牌|跟注|下注|加注|全下|全押|call|raise|bet|all[-]?in)[+\d.,]+", text)


def _automatic(text):
    # Short, clipped and mixed case OCR fragments need explicit review.
    return (usable(text) and len(text)>=2 and not text.isdecimal()
            and re.fullmatch(r"[\w·丶]+",text) is not None
            and (not text.isascii() or len(text)>=4))


def _terminal_check(sample,name):
    """Independent glyph check for a CJK line ending, using local read-only fonts."""
    import cv2
    import numpy as np
    if not re.fullmatch(r"[一-鿿]{4,}",name):
        return False
    def norm(q,threshold):
        y,x = np.where(q>threshold)
        if len(x)<20:
            return None
        box = q[min(y):max(y)+1,min(x):max(x)+1]
        box = cv2.resize(box,(26,28),interpolation=cv2.INTER_LINEAR).astype("float32")
        return cv2.GaussianBlur(box,(5,5),1)
    x = np.where(sample>=110)[1]
    width = round((max(x)+1-min(x))/len(name))
    if not 17<=width<=19:
        return False
    actual = norm(sample[:,max(x)+1-width:max(x)+1],90)
    if actual is None:
        return False
    try:
        from PIL import Image, ImageDraw, ImageFont
        for family in ("simhei.ttf","simsun.ttc"):
            font = ImageFont.truetype(str(Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/family),18)
            buf = Image.new("L",(48,48))
            ImageDraw.Draw(buf).text((4,4),name[-1],font=font,fill=255)
            expected = norm(np.asarray(buf),100)
            if expected is None or cv2.matchTemplate(actual,expected,cv2.TM_CCOEFF_NORMED)[0,0]<.72:
                return False
    except (ImportError, OSError, ValueError):
        return False
    return True


def _read_chips(samples,scale=2,language="chi_sim"):
    """Read the native pixels in a single local OCR batch, outside live capture."""
    import cv2
    import numpy as np
    exe = shutil.which("tesseract")
    if not exe:
        installed = Path("C:/Program Files/Tesseract-OCR/tesseract.exe")
        if not installed.is_file():
            return []
        exe = str(installed)
    if not samples:
        return []
    # A 20-pixel high strip with 16 pixels of whitespace either side.
    row_height = 20*scale+32
    sheet = np.vstack([cv2.copyMakeBorder(255-cv2.resize(sample,None,fx=scale,fy=scale,
                       interpolation=cv2.INTER_CUBIC),16,16,20,20,cv2.BORDER_CONSTANT,value=255)
                       for _,_,sample in samples])
    try:
        result = subprocess.run([exe,"stdin","stdout","-l",language,"--psm","6","tsv"],
            input=cv2.imencode(".png",sheet)[1].tobytes(),capture_output=True,timeout=5,
            check=True,env=dict(os.environ,OMP_THREAD_LIMIT="1"),
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        words = defaultdict(list)
        for line in result.stdout.decode("utf8").splitlines()[1:]:
            cols = line.split("\t",11)
            if len(cols)!=12 or cols[0]!="5" or not cols[-1].strip():
                continue
            y, height = int(cols[7]), int(cols[9])
            n = y//row_height
            if (y+height-1)//row_height==n and 0<=n<len(samples):
                words[n].append((cols[-1].strip(),round(float(cols[10]))))
    except (subprocess.SubprocessError, OSError, ValueError):
        return []
    out = []
    for n,tokens in words.items():
        seat,index,sample = samples[n]
        name = "".join(t[0] for t in tokens)
        if _automatic(name):
            scores = [v for _,v in tokens]
            glyph = (len(scores)==len(name) and scores[-1]<70 and min(scores[:-1])>=80
                     and _terminal_check(sample,name))
            out.append((seat,index,name,min(scores),round(sum(scores)/len(scores),1),glyph))
    return out


def _chip(frame,seat):
    """H5 compact, original recording resolution, before interpolation of the table."""
    import numpy as np
    from ..h5_names import name_rect
    x,y,_,_ = name_rect(seat,"compact")
    left = int(x*1.5)+9
    top = int(y*1.5)+(22,14,18,15,13,13,15,18,14)[seat-1]
    crop = frame[top:top+20,left:left+135]
    # Action ribbons, cards and red buy-in overlays are not name glyphs.
    b,g,r = crop.astype("int16").transpose(2,0,1)
    if (((b>g+25)|(r>g+25)).sum()>40 or np.median(g[:,35:-35])-np.median(g[:,:15])>32):
        return None
    ink = np.min(crop,axis=2)
    low = float(np.median(ink))
    spread = float(ink.max())-low
    if spread<50:
        return None
    q = np.clip((ink.astype(float)-low)*255/spread,0,255).astype("uint8")
    y,x = np.where(q>=110)
    if len(x)<34 or len(x)>1080 or abs((int(min(x))+int(max(x)))/2-67)>14:
        return None
    return q,spread


def _template_score(ink,label):
    """Corroborate a specific OCR reading against the existing, read-only assets."""
    import cv2
    from ..h5_names import name_templates
    if ink is None:
        return None
    best = other = 0.
    try:
        for name,patch in name_templates():
            height,width = patch.shape
            if height>ink.shape[0] or width>ink.shape[1]:
                continue
            _,score,_,(x,y) = cv2.minMaxLoc(cv2.matchTemplate(ink,patch,cv2.TM_CCOEFF_NORMED))
            if abs(x+width/2-ink.shape[1]/2)>9 or not 2<=y<=19:
                continue
            if name==label:
                best=max(best,score)
            else:
                other=max(other,score)
    except (OSError, ValueError, cv2.error):
        return None
    return round(best,4) if best>=.80 and best-other>=.20 else None


def _native(video, times, start, stop, seats, inks):
    """Select separated, clear, consistent images. A cached name is not an OCR vote."""
    import cv2
    from ..calibration import H5_ENCODED_SIZE, REFERENCE_SIZE
    from ..h5_831 import table_geometry
    from ..h5_names import name_ink, name_rect
    if not seats or stop<=start:
        return []
    selected = defaultdict(list)
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT)!=len(times):
            return []
        indices = {start+round((stop-start)*step/10) for step in range(11)}
        # Early folds dim the label for the remainder of a long hand.
        indices.update(min(stop,start+n) for n in (2,5,10))
        for index in sorted(indices):
            if not cap.set(cv2.CAP_PROP_POS_FRAMES,index):
                continue
            ok,img = cap.read()
            if (not ok or cap.get(cv2.CAP_PROP_POS_FRAMES)!=index+1
                    or img.shape!=(*H5_ENCODED_SIZE[::-1],3)):
                continue
            canonical=cv2.resize(img,REFERENCE_SIZE,interpolation=cv2.INTER_AREA)
            if table_geometry(canonical)!="compact":
                continue
            for seat in seats:
                previous = selected[seat]
                if previous and times[index]-times[previous[-1][0]]<150_000_000:
                    continue
                chip = _chip(img,seat)
                if chip is not None:
                    x,y,r,b=name_rect(seat,"compact")
                    inks[seat,index]=name_ink(canonical[y:b,x:r])
                    previous.append((index,*chip))
    except cv2.error:
        return []
    finally:
        cap.release()
    samples = []
    for seat,items in selected.items():
        if len(items)<2:
            continue
        def similar(a,b):
            return cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED)[0,0]>=.935
        clusters = [[t for t in items if similar(q,t[1])] for _,q,_ in items]
        matches = max(clusters,key=len)
        if len(matches)<2 or any(len(c)>=2 and not set(i for i,_,_ in c).intersection(
                i for i,_,_ in matches) for c in clusters):
            continue
        bright = [item for item in matches if item[2]>=150]
        if len(bright)>=3:
            matches=bright
        for j in sorted({0,len(matches)//2,len(matches)-1}):
            i,chip,_ = matches[j]
            samples.append((seat,i,chip))
    return sorted(samples,key=lambda item:(item[1],item[0]))


def _inputs(video,state,cache):
    key = (video.resolve(),state["video_sha256"],state["frames_sha256"],
           state["total"],state["first_ns"],state["last_ns"])
    if cache.get("sealed262")!=key:
        archive82.verify_files(video,state)
        rows = list(archive82.read_evidence(video,state))
        cache.update(sealed262=key,rows262=rows,times262=[stamp for stamp,_ in rows])
    return cache["rows262"],cache["times262"]


def _directory(history):
    with closing(connect(history,read_only=True)) as db:
        names = dict(db.execute("SELECT canonical_name,canonical_name FROM players WHERE platform='wepoker'"))
        names.update(db.execute("""SELECT a.observed_name,p.canonical_name FROM aliases a
                             JOIN players p ON p.id=a.player_id WHERE a.platform='wepoker'"""))
        return names


def _resolve(rows,labels,seats,start,stop,scan,inks=None):
    names, canonical, notes, missing = {}, {}, {}, []
    for seat in seats:
        manual, known, raw = {}, {}, {}
        for index in range(start,stop+1):
            item = rows[index][1][seat-1]
            name = item["name"] or item["raw"]
            if item["manual"]:
                manual.setdefault(name,index)
            elif name in labels:
                known.setdefault(name,index)
            elif name:
                raw.setdefault(name,index)
        proof = notes[seat] = dict(manual=manual,known=known,readings=raw)
        images = defaultdict(dict)
        for s,i,text,minimum,avg,glyph in scan:
            if s==seat and start<=i<=stop and _automatic(text):
                images[text][i]=max(images[text].get(i,(-1,-1,False)),(minimum,avg,glyph),
                                    key=lambda q:(q[0]>=70,q[2],q[1]))
        # JSON object keys must preserve the digest over a save/reload round trip.
        proof["ocr"] = {text:{str(i):scores for i,scores in hits.items()}
                        for text,hits in images.items()}
        confirmed = {}
        for label,hits in images.items():
            clear = [i for i,(lo,mean,glyph) in hits.items() if lo>=70 and mean>=73 or glyph]
            if inks and label in labels and len(hits)>=2 and len(clear)<2:
                # A weak word cannot create a player. An exact, known template may corroborate it.
                matches={i:_template_score(inks.get((seat,i)),label) for i,(_,mean,_) in hits.items()
                         if mean>=70}
                if matches:
                    proof.setdefault("templates",{})[label]={str(i):v for i,v in matches.items()}
                    clear=sorted(set(clear)|{i for i,value in matches.items() if value is not None})
            if len(clear)>=2:
                confirmed[label] = clear
        existing = {labels.get(n,n) for n in known}
        visible = {labels.get(n,n) for n in confirmed}
        name = None
        if manual:
            if len(manual)==1 and usable(next(iter(manual))):
                name = next(iter(manual))
                proof.update(basis="manual",frames=[manual[name]])
                # Keep the original visible alias only when its ownership is exact.
                if len(confirmed)==1 and visible=={labels.get(name,name)}:
                    name = next(iter(confirmed))
                    proof.update(basis="manual_alias",frames=confirmed[name])
        elif len(existing|visible)==1:
            if len(confirmed)==1:
                name = next(iter(confirmed))
                proof.update(basis="native_repeated",frames=confirmed[name])
            elif known and not raw:
                name = next(iter(known))
                proof.update(basis="exact",frames=[known[name]])
        if name and usable(name):
            names[seat], canonical[seat] = name,labels.get(name,name)
        else:
            missing.append(seat)
            proof["basis"] = "conflict" if len(existing|visible)>1 or len(manual)>1 else "unconfirmed"
    counts = Counter(canonical.values())
    for seat in list(names):
        if counts[canonical[seat]]>1:
            missing.append(seat)
            notes[seat]["basis"] = "duplicate_identity"
            del names[seat],canonical[seat]
    return dict(status="pending" if missing else "verified",names=names,canonical=canonical,
                missing=sorted(missing),evidence=notes)


def resolve_hand(video,state,group,history,dealt,*,cache=None):
    """Keep local frames primary. Retain independent continuity proof separately."""
    video = Path(video)
    seats = sorted(dealt)
    if not seats or any(type(s) is not int or not 1<=s<=9 for s in seats) or len(set(seats))!=len(seats):
        raise ValueError("发牌座位无效")
    start,stop = group["start"],group["end"]
    if not 0<=start<=stop<state["total"]:
        raise ValueError("身份核实区间超出主录像")
    cache={} if cache is None else cache
    rows, times = _inputs(video,state,cache)
    directory = _directory(Path(history))
    initial = _resolve(rows,directory,seats,start,stop,())
    need = set(initial["missing"])
    need.update(s for s,n in initial["names"].items() if
                any(v==directory.get(n,n) and k!=v for k,v in directory.items()))
    inks={}
    # Keep a stable full-table layout available. OCR line segmentation can vary
    # when an earlier import has removed a known seat from the first pass.
    context = _native(video,times,start,stop,seats if need else [],inks)
    samples = [item for item in context if item[0] in need]
    scan = _read_chips(samples)
    result = _resolve(rows,directory,seats,start,stop,scan,inks) if scan else initial
    if scan and result["missing"]:
        latin = {(s,name) for s,_,name,*_ in scan if s in result["missing"] and name.isascii()}
        if latin:
            scans = _read_chips([t for t in samples if any(t[0]==s for s,_ in latin)],language="eng")
            scan.extend(t for t in scans if (t[0],t[2]) in latin)
        scan += _read_chips([t for t in samples if t[0] in result["missing"]
                             and not any(t[0]==s for s,_ in latin)],3)
        result = _resolve(rows,directory,seats,start,stop,scan,inks)
    if result["missing"] and len(context)>len(samples):
        strong={s for s,_,_,low,mean,glyph in scan if low>=70 and mean>=73 or glyph}
        retry={s for s in result["missing"] if s not in strong
               and result["evidence"][s]["basis"]=="unconfirmed"}
        if retry:
            # Additional readings can only corroborate an exact existing name
            # by its template. Each physical frame still has one vote.
            more=[t for t in _read_chips(context) if t[0] in retry and t[2] in directory
                  and _template_score(inks.get(t[:2]),t[2]) is not None]
            if more:
                result=_resolve(rows,directory,seats,start,stop,scan+more,inks)
                for seat in {t[0] for t in more}:
                    result["evidence"][seat]["full_layout"]=sorted(t[1] for t in more if t[0]==seat)
    # Only whole-hand review carries a bound fragment list and can prove
    # opening stacks and closing balances. Direct replay has just an interval.
    if result["missing"] and group.get("parts"):
        from .identity264 import supplement
        supplement(video,state,cache,rows,times,start,stop,result,directory,_read_chips)
    result.update(source=state["video_sha256"],frames_sha256=state["frames_sha256"],start=start,end=stop)
    return result
