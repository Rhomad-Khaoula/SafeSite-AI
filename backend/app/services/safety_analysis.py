"""Conservative person-to-PPE spatial association; never predicts absence classes."""

from typing import Any

CLASSES = ("Person", "Hardhat", "Safety Vest")


def _center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def associate_equipment(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    people = [item for item in detections if item["class_name"] == "Person"]
    equipment = [item for item in detections if item["class_name"] in {"Hardhat", "Safety Vest"}]
    associated: dict[int, set[str]] = {i: set() for i in range(len(people))}
    for gear in equipment:
        gx, gy = _center(gear["bbox_xyxy"])
        options: list[tuple[float, int]] = []
        for index, person in enumerate(people):
            x1, y1, x2, y2 = person["bbox_xyxy"]
            width, height = max(1.0, x2 - x1), max(1.0, y2 - y1)
            rx, ry = (gx - x1) / width, (gy - y1) / height
            if gear["class_name"] == "Hardhat":
                plausible = -0.08 <= rx <= 1.08 and -0.08 <= ry <= 0.42
            else:
                plausible = -0.08 <= rx <= 1.08 and 0.22 <= ry <= 0.88
            if plausible:
                px, py = _center(person["bbox_xyxy"])
                distance = ((gx - px) / width) ** 2 + ((gy - py) / height) ** 2
                options.append((distance, index))
        if options:
            associated[min(options)[1]].add(gear["class_name"])

    assessments = []
    for index, person in enumerate(people):
        has = associated[index]
        missing = [name for name in ("Hardhat", "Safety Vest") if name not in has]
        status = "conforme" if not missing else "a_verifier"
        if missing:
            reason = "Association non confirmée pour " + " et ".join(missing) + "; contrôle visuel requis."
        else:
            reason = "Casque et gilet détectés dans la zone de la personne."
        assessments.append({
            "person_index": index,
            "person_confidence": person["confidence"],
            "bbox_xyxy": person["bbox_xyxy"],
            "equipment": {name: name in has for name in ("Hardhat", "Safety Vest")},
            "status": status,
            "reason": reason,
        })
    return assessments
