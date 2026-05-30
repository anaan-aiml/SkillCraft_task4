# Traffic Accident Analysis Report

## Executive Findings

- Analyzed 5,000 cleaned accident records from 2017-08-01 to 2019-08-30.
- Peak accident hour in the analyzed sample: 17:00.
- Most frequent accident day: Tuesday.
- Best ML model: Gradient Boosting with accuracy 0.738 and macro F1 0.548.
- Top severity drivers: accident_duration_min, Distance(mi), Pressure(in), hour, day_of_week.

## Business Recommendations

- Prioritize enforcement, signage, and incident-response staffing around peak accident hours and recurring high-frequency corridors.
- Use weather-sensitive messaging during rain, storm, snow, fog, and low-visibility conditions.
- Audit intersections with repeated crashes, especially where junction, crossing, stop, or traffic-signal indicators are common.
- Deploy city/state dashboards that track severity, weather, lighting, and location trends monthly.

## Dataset Limitations

The provided US Accidents dataset does not contain driver age, vehicle type, speed limit, rural/urban classification, or explicit road-surface labels. The project documents this and uses defensible proxy variables already present in the file.
