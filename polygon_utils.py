"""
polygon_utils.py
-----------------
Reads an xBD label JSON file and extracts, for every building polygon:
  - the damage class (subtype)
  - the centroid point   (used as a SAM point-prompt)
  - the bounding box     (used as a SAM box-prompt)

xBD label JSON structure (simplified):
{
  "features": {
    "xy": [
      {
        "properties": {"feature_type": "building", "subtype": "no-damage", "uid": "..."},
        "wkt": "POLYGON ((x1 y1, x2 y2, x3 y3, ...))"
      },
      ...
    ]
  }
}
"""  

import json
from shapely import wkt as shapely_wkt


def load_buildings_from_label(label_path):
    """
    Returns a list of dicts, one per building polygon found in the label file:
    [
        {
            "uid": "...",
            "damage_class": "no-damage" | "minor-damage" | "major-damage" | "destroyed" | "un-classified",
            "centroid": (cx, cy),
            "bbox": (x_min, y_min, x_max, y_max),
        },
        ...
    ]   
    """  
    with open(label_path, "r") as f:
        data = json.load(f)

    buildings = []  

    features = data.get("features", {}).get("xy", [])
    for feature in features:
        props = feature.get("properties", {})

        # Only care about buildings (there can be other feature types e.g. environmental factors)
        if props.get("feature_type", "building") != "building":
            continue   

        damage_class = props.get("subtype", "un-classified")         #if subtype donot exist then use unclassified
        uid = props.get("uid", "unknown")                            #if no uid then use the id =unknown
        wkt_str = feature.get("wkt", None)                           

        if not wkt_str:
            continue

        try:
            polygon = shapely_wkt.loads(wkt_str)
        except Exception:
            # Skip malformed polygons rather than crashing the whole run
            continue

        if polygon.is_empty:
            continue
        
        centroid = polygon.centroid
        x_min, y_min, x_max, y_max = polygon.bounds

        buildings.append({
            "uid": uid,
            "damage_class": damage_class,
            "centroid": (centroid.x, centroid.y),
            "bbox": (x_min, y_min, x_max, y_max),
        })

    return buildings  
  
