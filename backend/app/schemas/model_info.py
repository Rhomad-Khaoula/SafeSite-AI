from pydantic import BaseModel


class ModelInfoResponse(BaseModel):
    status: str
    model_name: str
    task: str
    weights_file: str
    num_classes: int
    classes: list[str]
    device: str
