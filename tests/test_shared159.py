import multiprocessing as mp
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from poker_ai_pro.offline_review import ocr159 as o


def probe(shared,send):
    with patch.object(o,"_runtime",return_value="A"):
        o.install(shared)
        # Use a deterministic stand-in for the external process.
        memo=o._worker
        run=memo.wrap("image_to_data",lambda *a,**k: {"text":["77"]})
        img=np.zeros((188,315),np.uint8)
        opts=dict(config="--psm 6 -c tessedit_char_whitelist=0123456789",
                  timeout=2,output_type="dict")
        run(img,**opts)["text"].clear()
        send.send((run(img,**opts),o.stats()))
        send.close()


class SharedCache(TestCase):
    def test_pool_only_and_copy(self):
        ctx=mp.get_context("spawn")
        shared=o.create_shared(ctx)
        self.assertLessEqual(len(shared[0]),13<<20)
        for ring,hits in [(shared,0),(shared,1),(o.create_shared(ctx),0)]:
            rx,tx=ctx.Pipe(duplex=False)
            proc=ctx.Process(target=probe,args=(ring,tx))
            proc.start()
            tx.close()
            try:
                self.assertTrue(rx.poll(45))
                value,stats=rx.recv()
                self.assertEqual(value,{"text":["77"]})
                self.assertEqual(stats["shared_hits"],hits)
                self.assertEqual(stats["misses"],1-hits)
            finally:
                rx.close()
                proc.join(15)
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
            self.assertEqual(proc.exitcode,0)

    def test_never_trust_fingerprint_or_corrupted_payload(self):
        ring=o.create_shared(mp.get_context("spawn"))
        key=(b"config",b"A"*225000)
        self.assertTrue(o._shared_access(ring,key,b'"answer"'))
        self.assertEqual(o._shared_access(ring,key),b'"answer"')
        buf=memoryview(ring[0]).cast("B")
        start=bytes(buf).index(b"config"+b"A"*50)
        buf[start+8]=66
        self.assertIsNone(o._shared_access(ring,key))
        buf[start+8]=65
        buf[start+6+225001]=66
        self.assertIsNone(o._shared_access(ring,key))
        self.assertFalse(o._shared_access(ring,(b"a",b"b"*400000)))

    def test_contention_and_failure_are_local(self):
        ctx=mp.get_context("spawn")
        ring=o.create_shared(ctx)
        for lock in ring[1]:
            lock.acquire()
        try:
            self.assertFalse(o._shared_access(ring,(b"conf",b"pixels")))
        finally:
            for lock in ring[1]:
                lock.release()
        broken=Mock()
        broken.RawArray.side_effect=OSError("no shared buffer")
        self.assertIsNone(o.create_shared(broken))
        with patch.object(o,"_runtime",return_value="agent"):
            cache=o._Memo(shared=())
            fn=Mock(return_value="99")
            run=cache.wrap("image_to_string",fn)
            for i in range(2):
                self.assertEqual(run(np.zeros((1,2),np.uint8),
                    config="--psm 7 -c tessedit_char_whitelist=0123456789",timeout=1),"99")
            self.assertEqual(fn.call_count,1)
            self.assertEqual(cache.shared_skips,1)

