"""Exact raw template and scalar scores, scoped to one sealed-video worker."""
from collections import OrderedDict
import multiprocessing

import cv2


class Memo:
    """Both input byte strings participate. No player, name or match decision is cached."""
    def __init__(self,limit=12<<20):
        self.limit=limit
        self.entries=OrderedDict()
        self.used=self.hits=self.misses=0

    def read(self,kind,image,template,compute):
        size=image.nbytes+template.nbytes
        if not 0<size<=32768:
            return compute()
        key=(kind,*( (x.shape,x.strides,x.dtype.str,x.tobytes()) for x in (image,template)))
        if key in self.entries:
            self.entries.move_to_end(key)
            self.hits+=1
            return self.entries[key][0]
        self.misses+=1
        result=compute()
        if hasattr(result,"nbytes"):
            size+=result.nbytes
            result.flags.writeable=False
        if size<=self.limit:
            self.entries[key]=(result,size)
            self.used+=size
            while self.used>self.limit or len(self.entries)>8192:
                _,(_,bytes_used)=self.entries.popitem(last=False)
                self.used-=bytes_used
        return result


class Names:
    """Intercept just the exact matrix in read_names, keeping all ranking and duplicate checks."""
    def __init__(self,memo):
        self.memo=memo

    def __getattr__(self,name):
        return getattr(cv2,name)

    def matchTemplate(self,image,template,method):
        return self.memo.read(("matrix",method),image,template,
                              lambda:cv2.matchTemplate(image,template,method))


def install():
    if multiprocessing.parent_process() is None:
        raise RuntimeError("Child process required")
    from .. import h5_names,vision,replay_cues,replay_evidence
    memo=Memo()
    score=vision.score_template
    def cached(image,template):
        return memo.read("score",image,template,lambda:score(image,template))
    for module in (vision,replay_cues,replay_evidence):
        if module.score_template is score:
            module.score_template=cached
    h5_names.cv2=Names(memo)
    return memo
