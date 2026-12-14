# Application data flow model — CHM

Schéma général (modèle IoT simplifié).

```mermaid
flowchart LR
    Sensor["Sensor"]
    Data(["Data"])
    DP(["Data_Processing"])
    Display["Display"]

    Sensor -->|"Collect_data"| Data
    Data -->|"Send_data"| DP
    DP -->|"Processed_data"| Data
    Data -->|"Display_response"| Display
```

## Correspondance avec le projet CHM

| Schéma | Projet CHM | Couche |
|--------|------------|--------|
| **Sensor** | Capteur médical (`SENSOR`) | Edge |
| **Data** | Module client (`clientModule`) | Mobile |
| **Data_Processing** | Modules de traitement | Fog / Cloud |
| **Display** | Écran patient (`DISPLAY`) | Edge |

## Couche réseau (sous le flux logique)

```mermaid
flowchart TB
    subgraph Logic["Flux application"]
        S[Sensor] -->|Collect_data| D([Data / clientModule])
        D -->|Send_data| P([Data_Processing])
        P -->|Processed_data| D
        D -->|Display_response| DIS[Display]
    end

    subgraph Network["Infrastructure fog"]
        D -.->|via Gateway| GW[Gateway relais]
        GW -.-> FOG[Nœud Fog]
        FOG -.->|fallback| CLD[Cloud]
        P -.-> FOG
    end
```
