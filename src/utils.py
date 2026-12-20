import base64
import io
from PIL import Image, ImageDraw
from src.config import COLORS
from api.schemas import Detection

def annotate(image: Image.Image, detections: list[Detection]) -> bytes:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for d in detections:
        x1, y1, x2, y2 = d.bbox_xyxy
        color = COLORS[d.class_name]
        draw.rectangle((x1,y1,x2,y2),outline=color,width=max(2,round(canvas.width/350)))
        label = f"{d.class_name} {d.confidence:.0%}"
        l,t,r,b = draw.textbbox((0,0),label)
        top=max(0,y1-(b-t)-8)
        left=min(max(0,x1),max(0,canvas.width-(r-l)-8))
        draw.rectangle((left,top,left+r-l+8,top+b-t+8),fill=color)
        draw.text((left+4,top+4-t),label,fill="white")
    buffer=io.BytesIO()
    canvas.save(buffer,format="JPEG",quality=88)
    return buffer.getvalue()

def as_base64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")
