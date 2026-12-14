# Schéma d'architecture — Cardiovascular Health Monitoring (CHM)

## 1. Modèle logique (référence IoT santé)

Flux général IoT santé : capteur → client → traitement → stockage → actionneur.

```mermaid
flowchart LR
    Sensor(["Sensor"])
    Actuator(["Actuator"])
    CM(["Client Module"])
    PM(["Processing Module"])
    SM(["Storage Module"])

    Sensor -->|"IoT Sensor"| CM
    CM -->|"Raw_Data"| PM
    PM -->|"Result_Data"| CM
    CM -->|"Response"| Actuator
    PM -->|"Processed Data"| SM
    SM -->|"Acknowledgement"| PM
```

---

## 2. Ton implémentation CHM (modules réels iFogSim)

Équivalence avec le modèle ci-dessus :

| Schéma référence | Module CHM | Nœud physique |
|---------------|------------|-----------------|
| Client Module | `clientModule` | Mobile (patient) |
| Processing Module | `mService1` → `mService2` + `mService3` | Fog / Cloud |
| Storage Module | *non implémenté* | — |
| Sensor | `SENSOR` | Capteur → Mobile |
| Actuator | `DISPLAY` | Écran → Mobile |

```mermaid
flowchart LR
    Sensor(["Sensor"])
    Actuator(["Actuator\nDISPLAY"])
    CM(["clientModule\n(Mobile)"])
    M1(["mService1\nFiltrage"])
    M2(["mService2\nAnalyse 1"])
    M3(["mService3\nAnalyse 2"])

    Sensor -->|"SENSOR\n(IoT Sensor)"| CM
    CM -->|"RAW_DATA\n(Raw_Data)"| M1
    M1 -->|"FILTERED_DATA1"| M2
    M1 -->|"FILTERED_DATA2"| M3
    M2 -->|"RESULT1\n(Result_Data)"| CM
    M3 -->|"RESULT2\n(Result_Data)"| CM
    CM -->|"RESULT1_DISPLAY\nRESULT2_DISPLAY\n(Response)"| Actuator
```

---

## 3. Architecture complète (logique + physique)

Couches réseau fog : Mobile → Gateway (relais) → Fog → Cloud.

```mermaid
flowchart TB
    subgraph Edge["Couche Edge"]
        S(["Sensor"])
        A(["Actuator DISPLAY"])
        M(["Mobile\nclientModule"])
    end

    subgraph Gateway["Couche Gateway"]
        GW(["Gateway\nrelais"])
    end

    subgraph Fog["Couche Fog FCL"]
        F1(["fog1 … fog12\nmService1/2/3"])
    end

    subgraph Cloud["Couche Cloud"]
        C(["cloud\nfallback"])
    end

    S -->|"6 ms"| M
    A -->|"1 ms"| M
    M -->|"2 ms"| GW
    GW -->|"5 ms"| F1
    F1 -->|"100 ms"| C

    S -.->|"données"| M
    M -.->|"RAW_DATA"| F1
    F1 -.->|"RESULT"| M
    M -.->|"affichage"| A
```

---

## 4. Boucle de latence (AppLoop)

Chemin mesuré pour la latence totale :

```
SENSOR → clientModule → mService1 → mService2 → clientModule → DISPLAY
```

*(mService3 existe dans l'application mais n'est pas dans cette boucle de mesure.)*
