"""API commands of the VLM server (used by the vision API through the unix socket).

Kept apart from vlm-server.py so it can be tested with a fake model, without a GPU.

Commands (request dicts, see handle()):
  encode_image  {path}                          encode a file and keep it as THE cached image
  query_image   {path | image_id, question, brief=True}
  detect_image  {path | image_id, question, out=None}
  points_image  {path | image_id, question, out=None}

With `path` the image is encoded for this call only and nothing is cached. With
`image_id` the cached embeddings are used and the ~1.8 s encode is skipped. There is
exactly one cached image (embeddings are large and the Jetson is short on RAM): it is
shared with the interactive console's "current image", so encoding a new image, here
or in the console, expires the previous id. A stale id returns code "image_expired".

Replies are dicts; failures are {"error": str, "code": str|None} and never raise, since
an exception in the server loop would cost a ~90 s model reload.
"""
import time

from PIL import Image


class ImageExpired(Exception):
    pass


class VlmApi:
    def __init__(self, model, slot_get, slot_set, sync=None, draw_boxes=None,
                 draw_points=None):
        """slot_get() -> (embeds, pil_image); slot_set(embeds, pil_image): the cached
        image, owned by the server so the console commands see the same one."""
        self.model = model
        self.slot_get, self.slot_set = slot_get, slot_set
        self.sync = sync or (lambda: None)
        self.draw_boxes = draw_boxes
        self.draw_points = draw_points
        self.image_id = 0                  # 0 = nothing cached

    def invalidate(self):
        """The console replaced the cached image: ids handed out so far are stale."""
        self.image_id += 1

    # -- helpers -----------------------------------------------------------

    def _load(self, path):
        return Image.open(path).convert("RGB")

    def _resolve(self, request):
        """-> (embeds, pil_image, used_cache, encode_seconds)."""
        image_id = request.get("image_id")
        if image_id is not None:
            embeds, image = self.slot_get()
            if embeds is None or image is None or image_id != self.image_id:
                raise ImageExpired(
                    f"image_id {image_id} expired (current: "
                    f"{self.image_id if embeds is not None else 'none'}); encode again")
            return embeds, image, True, 0.0
        t0 = time.time()
        image = self._load(request["path"])
        embeds = self.model.encode_image(image)
        self.sync()
        return embeds, image, False, time.time() - t0

    # -- commands ----------------------------------------------------------

    def encode_image(self, request):
        t0 = time.time()
        image = self._load(request["path"])
        embeds = self.model.encode_image(image)
        self.sync()
        self.slot_set(embeds, image)
        self.image_id += 1
        return {"image_id": self.image_id, "size": list(image.size),
                "timings": {"encode": round(time.time() - t0, 2)}}

    def query_image(self, request):
        embeds, image, cached, t_enc = self._resolve(request)
        question = str(request["question"])
        if request.get("brief", True):
            question = f"{question}. Answer in a single short sentence."
        t0 = time.time()
        answer = self.model.query(embeds, question)["answer"]
        self.sync()
        return {"answer": answer, "size": list(image.size),
                "image_id": self.image_id if cached else None,
                "timings": {"encode": round(t_enc, 2), "query": round(time.time() - t0, 2)}}

    def detect_image(self, request):
        embeds, image, cached, t_enc = self._resolve(request)
        question = str(request["question"])
        t0 = time.time()
        objects = self.model.detect(embeds, question)["objects"]
        self.sync()
        t_op = time.time() - t0
        out = request.get("out")
        if out and self.draw_boxes:
            self.draw_boxes(image, objects, question, out)
        return {"objects": objects, "size": list(image.size), "image": out,
                "image_id": self.image_id if cached else None,
                "timings": {"encode": round(t_enc, 2), "detect": round(t_op, 2)}}

    def points_image(self, request):
        embeds, image, cached, t_enc = self._resolve(request)
        question = str(request["question"])
        t0 = time.time()
        points = self.model.point(embeds, question)["points"]
        self.sync()
        t_op = time.time() - t0
        out = request.get("out")
        if out and self.draw_points:
            self.draw_points(image, points, question, out)
        return {"points": points, "size": list(image.size), "image": out,
                "image_id": self.image_id if cached else None,
                "timings": {"encode": round(t_enc, 2), "points": round(t_op, 2)}}

    COMMANDS = ("encode_image", "query_image", "detect_image", "points_image")

    def handle(self, request):
        cmd = request.get("cmd")
        try:
            return getattr(self, cmd)(request)
        except ImageExpired as e:
            return {"error": str(e), "code": "image_expired"}
        except KeyError as e:
            return {"error": f"missing field {e}", "code": None}
        except Exception as e:                      # keep the server alive
            return {"error": f"{type(e).__name__}: {e}", "code": None}
