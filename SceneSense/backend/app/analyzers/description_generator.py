"""
Natural language scene description — sounds like a human observer, not a data report.
"""


class DescriptionGenerator:

    def generate(self, analysis: dict) -> str:
        parts = []

        env     = analysis.get("environment", {})
        clip    = analysis.get("clip", {})
        yolo    = analysis.get("yolo", {})
        scene   = analysis.get("scene", {})
        spatial = analysis.get("spatial", {})

        counts  = yolo.get("counts", {})
        total   = yolo.get("total", 0)

        scene_ctx    = env.get("scene_context", "unknown")
        sky_color    = env.get("sky_color", "unknown")
        cloud_pct    = env.get("cloud_coverage_pct", 0)
        rain         = env.get("rain_likelihood", "low")
        fog_density  = env.get("fog_density", "none")
        snow_pct     = env.get("snow_coverage_pct", 0)
        green_pct    = env.get("greenery_pct", 0)
        water_pct    = env.get("water_body_pct", 0)
        sand_pct     = env.get("sand_rock_pct", 0)
        visibility   = env.get("visibility", "good")
        urban_d      = env.get("urban_density", "low")
        crowd_d      = env.get("crowd_density", "none")
        traffic_d    = env.get("traffic_density", "none")
        road_cond    = env.get("road_condition", "unknown")
        construction = env.get("construction_detected", False)
        cleanliness  = env.get("cleanliness_score", 1.0)
        sun_vis      = env.get("sun_visible", False)
        moon_vis     = env.get("moon_visible", False)
        is_indoor    = "indoor" in scene_ctx

        room_type  = spatial.get("room_type", "unknown")
        room_conf  = spatial.get("room_type_confidence", 0.0)
        furniture  = spatial.get("furniture", [])

        weather_label    = self._clean((clip.get("weather") or {}).get("label", ""))
        tod_label        = self._clean((clip.get("time_of_day") or {}).get("label", ""))
        clip_scene_label = self._clean((clip.get("scene_type") or {}).get("label", ""))
        clip_scene_conf  = (clip.get("scene_type") or {}).get("confidence", 0)

        # ── 1. Opening — natural scene description ───────────────────────────
        if is_indoor:
            if room_type != "unknown" and room_conf >= 0.4:
                parts.append(f"I'm looking at a {room_type}.")
            elif clip_scene_conf > 0.45 and clip_scene_label:
                parts.append(f"I see {clip_scene_label.lower()}.")
            else:
                parts.append("I'm inside a room.")
        elif "outdoor-natural" in scene_ctx:
            if clip_scene_conf > 0.50 and clip_scene_label:
                parts.append(f"I see {clip_scene_label.lower()}.")
            else:
                parts.append("I'm viewing a natural outdoor environment.")
        elif "outdoor-urban" in scene_ctx:
            if clip_scene_conf > 0.50 and clip_scene_label:
                parts.append(f"I see {clip_scene_label.lower()}.")
            else:
                parts.append("I'm looking at an urban area.")
        elif "outdoor-night" in scene_ctx:
            parts.append("It's nighttime outdoors.")
        elif clip_scene_label and clip_scene_conf > 0.45:
            parts.append(f"I see {clip_scene_label.lower()}.")

        # ── 2. Time of day & weather ──────────────────────────────────────────
        if tod_label and not is_indoor:
            if "night" in tod_label:
                if moon_vis:
                    parts.append("The moon is out.")
            elif "day" in tod_label or "sun" in tod_label:
                if sun_vis:
                    parts.append("The sun is shining.")
                else:
                    parts.append(f"It's {tod_label.lower()}.")
            else:
                parts.append(f"It's {tod_label.lower()}.")

        # ── 3. Sky conditions ─────────────────────────────────────────────────
        if not is_indoor and sky_color not in ("unknown", "dark/night sky"):
            if cloud_pct > 80:
                parts.append(f"The sky is heavily overcast with clouds.")
            elif cloud_pct > 50:
                parts.append(f"There are quite a few clouds in the sky.")
            elif cloud_pct > 20:
                parts.append("Some clouds are visible.")
            elif "clear blue" in sky_color or "light blue" in sky_color:
                parts.append("The sky is clear and blue.")

        # ── 4. Weather phenomena ──────────────────────────────────────────────
        if not is_indoor:
            # Celestial
            celestial = scene.get("celestial")
            if celestial and celestial.get("confidence", 0) > 0.55:
                label = celestial["label"].lower()
                if "rainbow" in label:
                    parts.append("There's a rainbow visible in the sky!")
                elif "fog" in label or "mist" in label:
                    parts.append("The scene is shrouded in fog.")
                elif "rain" in label and "falling" in label:
                    parts.append("Rain is falling.")
                elif "snow" in label and "falling" in label:
                    parts.append("Snow is coming down.")

            # Atmospheric
            if fog_density in ("moderate", "dense"):
                parts.append(f"Visibility is reduced by {fog_density} fog.")
            if snow_pct > 20:
                parts.append("The ground is covered in snow.")
            elif snow_pct > 10:
                parts.append("There's some snow on the ground.")

            if rain == "high":
                parts.append("It looks like it might rain soon.")

            if road_cond == "wet":
                parts.append("The road is wet.")
            elif road_cond == "flooded":
                parts.append("There's flooding on the road.")

        # ── 5. Landscape & nature ─────────────────────────────────────────────
        if not is_indoor:
            natural = scene.get("natural_features")
            if natural and natural.get("confidence", 0) > 0.55:
                label = natural["label"].lower()
                if "mountain" in label or "hill" in label:
                    parts.append("Mountains rise in the distance.")
                elif "forest" in label or "trees" in label:
                    parts.append("Dense forest surrounds the area.")
                elif "river" in label or "stream" in label:
                    parts.append("A river flows through the scene.")
                elif "lake" in label or "water body" in label:
                    parts.append("There's a lake nearby.")
                elif "ocean" in label or "sea" in label:
                    parts.append("The ocean stretches out ahead.")
                elif "beach" in label:
                    parts.append("I'm viewing a beach.")
                elif "flower" in label:
                    parts.append("Flowers are blooming here.")
                elif "grass" in label or "meadow" in label:
                    parts.append("Open grassland extends across the view.")
                elif "desert" in label or "sand" in label:
                    parts.append("This is a desert landscape.")
                elif "snow" in label:
                    parts.append("Snow-covered terrain dominates the scene.")

            if green_pct > 40:
                parts.append("Lush vegetation covers much of the area.")
            elif green_pct > 15:
                parts.append("There's greenery scattered throughout.")

            if water_pct > 10:
                parts.append("Water is visible in the scene.")
            if sand_pct > 20:
                parts.append("Sandy terrain is prominent.")

        # ── 6. Indoor details ─────────────────────────────────────────────────
        if is_indoor and furniture:
            items = [f["label"] for f in furniture[:3]]
            if len(items) == 1:
                parts.append(f"There's a {items[0]} in the room.")
            elif len(items) == 2:
                parts.append(f"I can see a {items[0]} and a {items[1]}.")
            else:
                parts.append(f"I can see a {items[0]}, {items[1]}, and {items[2]}.")

        # ── 7. People & activity ──────────────────────────────────────────────
        person_count = counts.get("person", 0)
        if person_count == 1:
            parts.append("One person is in view.")
        elif person_count == 2:
            parts.append("Two people are present.")
        elif person_count > 2:
            if crowd_d == "dense":
                parts.append(f"A crowd of {person_count} people fills the scene.")
            else:
                parts.append(f"{person_count} people are visible.")

        # ── 8. Vehicles ───────────────────────────────────────────────────────
        vehicle_labels = ["car", "truck", "bus", "motorcycle", "bicycle",
                          "train", "boat", "airplane"]
        vehicles = {k: v for k, v in counts.items() if k in vehicle_labels and v > 0}
        if vehicles:
            v_list = []
            for k, v in vehicles.items():
                if v == 1:
                    v_list.append(f"a {k}")
                else:
                    v_list.append(f"{v} {k}s")
            if len(v_list) == 1:
                parts.append(f"There's {v_list[0]} here.")
            else:
                parts.append(f"I see {', '.join(v_list[:-1])} and {v_list[-1]}.")

        # ── 9. Animals ────────────────────────────────────────────────────────
        animal_labels = ["bird", "cat", "dog", "horse", "cow", "sheep",
                         "elephant", "bear", "zebra", "giraffe"]
        animals = {k: v for k, v in counts.items() if k in animal_labels and v > 0}
        if animals:
            a_list = []
            for k, v in animals.items():
                if v == 1:
                    a_list.append(f"a {k}")
                else:
                    a_list.append(f"{v} {k}s")
            if len(a_list) == 1:
                parts.append(f"There's {a_list[0]} in the scene.")
            else:
                parts.append(f"{', '.join(a_list[:-1])} and {a_list[-1]} are present.")

        # ── 10. Built environment ─────────────────────────────────────────────
        building = scene.get("building_type")
        if building and building.get("confidence", 0) > 0.55:
            label = building["label"].lower()
            if "skyscraper" in label:
                parts.append("Tall skyscrapers dominate the skyline.")
            elif "school" in label or "university" in label:
                parts.append("A school building is visible.")
            elif "hospital" in label:
                parts.append("A hospital is in view.")
            elif "airport" in label:
                parts.append("This is an airport.")
            elif "railway" in label or "train station" in label:
                parts.append("A railway station is visible.")
            elif "bridge" in label:
                parts.append("A bridge spans across.")
            elif "factory" in label or "industrial" in label:
                parts.append("Industrial buildings stand in the area.")
            elif "construction" in label:
                parts.append("Construction is underway.")

        if construction:
            parts.append("Construction work is happening.")

        # ── 11. Urban context ─────────────────────────────────────────────────
        if not is_indoor:
            if urban_d == "high" and traffic_d in ("moderate", "dense"):
                parts.append("This is a busy urban area with heavy traffic.")
            elif urban_d == "high":
                parts.append("The area is densely developed.")

            if cleanliness < 0.50:
                parts.append("The environment looks cluttered and dirty.")

        # ── 12. Nothing detected ──────────────────────────────────────────────
        if total == 0 and len(parts) <= 2:
            parts.append("The scene is relatively empty — no specific objects detected.")

        return " ".join(parts) if parts else "Analyzing the view..."

    # ── Label cleanup ─────────────────────────────────────────────────────────
    _LABEL_MAP: dict = {
        "a photo taken inside a room, bedroom, or home interior":    "indoor room",
        "a photo taken inside an office, workplace, or building interior": "indoor office",
        "a photo of a city street with buildings, roads and cars":   "city street",
        "a photo of a residential neighbourhood with houses and gardens": "residential neighborhood",
        "a photo of rural farmland or countryside fields":           "rural countryside",
        "a photo of a dense forest with many trees":                 "dense forest",
        "a photo of mountains and rocky peaks in nature":            "mountains and rocky peaks",
        "a photo of a sandy beach or ocean coastline":               "beach",
        "a photo of a dry desert landscape with sand dunes":         "desert landscape",
        "a photo of an industrial area with factories or warehouses":"industrial area",
        "a photo of a park or garden with flowers and trees":        "park",
        "a photo of a highway or motorway with vehicles":            "highway",
        "a photo of tall skyscrapers and a modern city skyline":     "city with skyscrapers",
        "a photo of a bridge over water or a valley":                "bridge",
        "a photo of an airport or railway station":                  "transport terminal",
        "a photo of a river, lake or calm water body":               "water body",
        "a photo of open grassland or a green meadow":               "grassland",
        "a photo of snow covered landscape or mountains":            "snowy landscape",
        "a photo taken on a bright clear sunny day with blue sky":   "sunny day",
        "a photo taken on a day with some clouds in the sky":        "partly cloudy",
        "a photo taken on a heavily overcast grey cloudy day":       "overcast day",
        "a photo taken in heavy rain with wet ground":               "rainy weather",
        "a photo taken in thick fog or mist reducing visibility":    "foggy",
        "a photo taken in snow with white ground":                   "snowy conditions",
        "a photo taken at night with artificial outdoor lighting":   "night",
        "a photo taken at night with artificial lighting":           "nighttime",
        "a photo taken at sunset or sunrise with orange or pink sky":"sunset",
        "a photo taken in hazy or dusty outdoor conditions":         "hazy",
        "a photo taken during the day with bright natural sunlight": "daytime, bright sunlight",
        "a photo taken during golden hour just before sunset":       "golden hour",
        "a photo taken just after sunrise in early morning light":   "early morning",
        "a photo taken at night in complete darkness with lights":   "nighttime",
        "a photo taken at dusk when sky turns dark blue":            "dusk",
        "a photo taken on a grey overcast day":                      "overcast",
        "a photo with harsh bright direct sunlight and shadows":     "harsh sunlight",
        "a photo with soft even natural daylight":                   "soft daylight",
        "a photo in low light or dim conditions":                    "low light",
        "a photo lit by artificial indoor lights":                   "artificial lighting",
        "a photo lit by street lights or neon signs at night":       "street lighting",
        "a photo with strong backlighting from the sky":             "backlit",
    }

    @classmethod
    def _clean(cls, label: str) -> str:
        if not label:
            return label
        mapped = cls._LABEL_MAP.get(label.lower().strip())
        if mapped:
            return mapped
        for prefix in [
            "a photo of a ", "a photo of an ", "a photo of ",
            "a photo taken on a ", "a photo taken at ",
            "a photo taken in ", "a photo taken during ",
            "a photo taken just ", "a photo taken with ",
            "a photo taken ", "a photo ", "taken ", "showing ",
        ]:
            if label.lower().startswith(prefix):
                label = label[len(prefix):]
                break
        return label.strip() if label else label
