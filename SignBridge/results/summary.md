# Results summary

Split mode: **by_person**; test people: ['p4']; train rows: 3182, test rows: 544

## Held-out test people

| model         |   accuracy |   precision_macro |   recall_macro |   f1_macro |   latency_ms_per_prediction |
|:--------------|-----------:|------------------:|---------------:|-----------:|----------------------------:|
| Random Forest |      0.717 |             0.704 |          0.65  |      0.625 |                      78.125 |
| MLP           |      0.787 |             0.789 |          0.738 |      0.738 |                       2.766 |

## Leave-one-person-out

| model         | left_out_person   |   accuracy |   precision_macro |   recall_macro |   f1_macro |
|:--------------|:------------------|-----------:|------------------:|---------------:|-----------:|
| Random Forest | p1                |      0.754 |             0.741 |          0.76  |      0.733 |
| Random Forest | p2                |      0.993 |             0.993 |          0.993 |      0.993 |
| Random Forest | p3                |      0.996 |             0.996 |          0.996 |      0.996 |
| Random Forest | p4                |      0.717 |             0.704 |          0.65  |      0.625 |
| MLP           | p1                |      0.812 |             0.815 |          0.818 |      0.811 |
| MLP           | p2                |      0.95  |             0.952 |          0.951 |      0.95  |
| MLP           | p3                |      0.892 |             0.908 |          0.893 |      0.889 |
| MLP           | p4                |      0.787 |             0.789 |          0.738 |      0.738 |

## Random split (optimistic, same people in train and test)

| model         |   random_split_accuracy |
|:--------------|------------------------:|
| Random Forest |                   0.989 |
| MLP           |                   0.983 |
