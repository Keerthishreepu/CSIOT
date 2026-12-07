# CICIoT2023 Dataset Analysis

## 1. Dataset Files
- Total CSV files: 63

## 2. Dataset Size
- Total Size: 8.66 GB
- Total Rows: 45019243

## 3. Columns
- Total Columns: 40
- Columns list: Header_Length, Protocol Type, Time_To_Live, Rate, fin_flag_number, syn_flag_number, rst_flag_number, psh_flag_number, ack_flag_number, ece_flag_number, cwr_flag_number, ack_count, syn_count, fin_count, rst_count, HTTP, HTTPS, DNS, Telnet, SMTP, SSH, IRC, TCP, UDP, DHCP, ARP, ICMP, IGMP, IPv, LLC, Tot sum, Min, Max, AVG, Std, Tot size, IAT, Number, Variance, Label

## 4. Data Types
- Numerical: 39
- Non-numerical: 1

## 5. Label Information
- Candidate label column: label

## 6. Attack Categories
- DDOS-ICMP_FLOOD, DDOS-UDP_FLOOD, DDOS-TCP_FLOOD, DDOS-RSTFINFLOOD, DDOS-PSHACK_FLOOD, DDOS-SYN_FLOOD, DDOS-SYNONYMOUSIP_FLOOD, DOS-UDP_FLOOD, DOS-TCP_FLOOD, DOS-SYN_FLOOD, BENIGN, MIRAI-GREETH_FLOOD, MIRAI-UDPPLAIN, MIRAI-GREIP_FLOOD, DDOS-ICMP_FRAGMENTATION, VULNERABILITYSCAN, MITM-ARPSPOOFING, DDOS-ACK_FRAGMENTATION, DDOS-UDP_FRAGMENTATION, DNS_SPOOFING, RECON-HOSTDISCOVERY, RECON-OSSCAN, RECON-PORTSCAN, DOS-HTTP_FLOOD, DDOS-SLOWLORIS, DDOS-HTTP_FLOOD, DICTIONARYBRUTEFORCE, BROWSERHIJACKING, COMMANDINJECTION, XSS, SQLINJECTION, RECON-PINGSWEEP, BACKDOOR_MALWARE, UPLOADING_ATTACK

## 7. Class Distribution
- Benign: 1051373
- Attack: 43967870

## 8. Missing Values
- Total Missing: 1498

## 9. Infinite Values
- Total Infinite: 991

## 10. Duplicate Records
- Note: Not calculated exactly due to memory constraints across 63 files.

## 11. Constant Features
- None

## 12. Potential Identifier/Leakage Columns
- Need further manual inspection (e.g., timestamps, IP addresses).

## 13. Initial Observations
- The dataset requires a standard train/test split.
