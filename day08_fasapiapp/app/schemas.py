from pydantic import BaseModel

class TextPost(BaseModel):
    title: str
    content: str

class PostResponse(BaseModel):
    title: str
    content: str