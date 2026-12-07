# M2 Feature Review Report

## 1. Context
Dataset: CICIoT2023. Total original columns: 40. Target column: `Label`.
In this phase, we analyze the features to handle data types, select useful numerical features, and protect against data leakage.

## 2. Feature Analysis

| Feature Name | Data Type | Usage Decision | Reason |
|--------------|-----------|----------------|--------|
| Header_Length | float64 | Keep | Standard flow property, measures size of packet headers. |
| Protocol Type | int64 | Keep | Indicates transport protocol (TCP, UDP, ICMP), highly predictive. |
| Time_To_Live | float64 | Keep | Measures packet lifespan. Often scrutinized as potential leakage if simulated from a fixed attacker distance. However, it's a legitimate packet property reflecting hop distance. We keep it, but it should be noted for sensitivity analysis. |
| Rate | float64 | Keep | Flow rate is crucial for DoS/DDoS detection. |
| fin_flag_number | float64 | Keep | TCP flag. Essential for identifying TCP-based attacks. |
| syn_flag_number | float64 | Keep | TCP flag. Essential for identifying SYN floods. |
| rst_flag_number | float64 | Keep | TCP flag. |
| psh_flag_number | float64 | Keep | TCP flag. |
| ack_flag_number | float64 | Keep | TCP flag. |
| ece_flag_number | float64 | Keep | TCP flag. |
| cwr_flag_number | float64 | Keep | TCP flag. |
| ack_count | int64 | Keep | Flow sequence metric. |
| syn_count | int64 | Keep | Flow sequence metric. |
| fin_count | int64 | Keep | Flow sequence metric. |
| rst_count | int64 | Keep | Flow sequence metric. |
| HTTP, HTTPS, DNS, Telnet, SMTP, SSH, IRC, TCP, UDP, DHCP, ARP, ICMP, IGMP, IPv, LLC | float64 | Keep | Protocol flags/counts. These represent application and network layer presence in the flow. They are standard network flow descriptors. |
| Tot sum | int64 | Keep | Flow size aggregate. |
| Min, Max, AVG, Std | int64/float64 | Keep | Packet size statistics. Very important for flow characterization. |
| Tot size | float64 | Keep | Total flow size. |
| IAT | float64 | Keep | Inter-arrival time. Very critical for timing-based attacks (Slowloris, Floods). |
| Number | int64 | **Exclude** | Identifier. This is simply a sequential packet/flow index which has no predictive value and can lead to artifact learning (overfitting to row order). |
| Variance | float64 | Keep | Packet size variance. |
| Label | object | Target | Used to generate `binary_label` (BENIGN -> 0, Attack -> 1). |

## 3. Exclusions & Leakage Management
- **Excluded Features:** `Number`. Reason: Sequential identifier.
- **Potential Leakage Noted:** `Time_To_Live` and specific protocol combinations might strongly correlate with the attack generation script's default settings rather than the generic attack signature. For M2, we retain them to maintain baseline comparability with the base paper, but sensitivity analysis is recommended in later stages.
