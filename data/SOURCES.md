# Training data sources

All training/validation clips are short labeled time ranges of public YouTube videos (exact ranges: `segments.csv`).
Only MediaPipe keypoints derived from them are stored in this repository; the videos themselves are not redistributed.

72 videos, 66 channels, 157 segments, 26.9 min in total.

| Video | Channel | Classes | Segments | Seconds |
|---|---|---|---|---|
| [tk2lWSP8qFQ](https://www.youtube.com/watch?v=tk2lWSP8qFQ) | ACA Rehab Council | squat_kneecave | 1 | 14.0 |
| [YlmJJ_QGYtA](https://www.youtube.com/watch?v=YlmJJ_QGYtA) | Activ Therapy Health Clinics | bss_correct | 2 | 63.0 |
| [Y1axun5v88s](https://www.youtube.com/watch?v=Y1axun5v88s) | ACTIVCORE | squat_correct, squat_kneecave | 2 | 21.3 |
| [geDnKLneHV4](https://www.youtube.com/watch?v=geDnKLneHV4) | Andrew Kwong (DeltaBolic) | pushup_hipsag | 1 | 2.7 |
| [ldam-in_I1k](https://www.youtube.com/watch?v=ldam-in_I1k) | Arend Gelders | bss_correct | 1 | 15.0 |
| [Ir1Gv5DxrjU](https://www.youtube.com/watch?v=Ir1Gv5DxrjU) | ArielYu_Fit | bss_correct, bss_wrong | 2 | 9.2 |
| [wcu8cuaepbo](https://www.youtube.com/watch?v=wcu8cuaepbo) | Ascend Physical Therapy | bss_correct | 2 | 38.7 |
| [cclUh49qOww](https://www.youtube.com/watch?v=cclUh49qOww) | BELLS OF STEEL | deadlift_correct | 2 | 15.2 |
| [LpnCDCaMsFU](https://www.youtube.com/watch?v=LpnCDCaMsFU) | BenchmarkStrength | squat_correct | 1 | 11.0 |
| [te5HwltB8SE](https://www.youtube.com/watch?v=te5HwltB8SE) | BenchmarkStrength | deadlift_correct | 1 | 11.5 |
| [7TtbyQ8wQqI](https://www.youtube.com/watch?v=7TtbyQ8wQqI) | billyrobbinfit | bss_correct | 1 | 12.0 |
| [rKROY8wvapU](https://www.youtube.com/watch?v=rKROY8wvapU) | Body Solutions London | pushup_hipsag | 1 | 10.0 |
| [ZLJBfYF_oO0](https://www.youtube.com/watch?v=ZLJBfYF_oO0) | Born Fitness | squat_correct | 2 | 6.4 |
| [cGIEZFcA-iw](https://www.youtube.com/watch?v=cGIEZFcA-iw) | BurbNBougie | pushup_correct | 1 | 25.5 |
| [IODxDxX7oi4](https://www.youtube.com/watch?v=IODxDxX7oi4) | Calisthenicmovement | pushup_correct | 8 | 98.8 |
| [GMVUfwqLtjM](https://www.youtube.com/watch?v=GMVUfwqLtjM) | Dom The Fitness Dietitian | deadlift_correct | 1 | 27.0 |
| [jsh1jlaK-O8](https://www.youtube.com/watch?v=jsh1jlaK-O8) | Dr. Allan Bacon | deadlift_correct | 1 | 53.0 |
| [fjuZGrlWLbY](https://www.youtube.com/watch?v=fjuZGrlWLbY) | Fitness Culture | squat_correct | 2 | 19.6 |
| [1ueogZj48Vg](https://www.youtube.com/watch?v=1ueogZj48Vg) | FitwithPari | pushup_correct, pushup_hipsag | 3 | 19.9 |
| [MV3pPDu95bI](https://www.youtube.com/watch?v=MV3pPDu95bI) | Gp Fitness | squat_correct, squat_kneecave | 4 | 16.8 |
| [OFjavNHSaCw](https://www.youtube.com/watch?v=OFjavNHSaCw) | Greysteel: Fitness After Fifty | deadlift_correct, deadlift_roundback | 6 | 60.4 |
| [PVU2fGcQqLk](https://www.youtube.com/watch?v=PVU2fGcQqLk) | Gym motivation Fitness Freek | bss_correct | 1 | 35.0 |
| [oNStgs_kmkY](https://www.youtube.com/watch?v=oNStgs_kmkY) | Health & High Performance | bss_correct | 2 | 12.3 |
| [WEywBCN6jto](https://www.youtube.com/watch?v=WEywBCN6jto) | Heather Robertson | deadlift_correct, deadlift_roundback | 2 | 16.0 |
| [LLyhvvdcLB8](https://www.youtube.com/watch?v=LLyhvvdcLB8) | Horton Barbell | squat_correct | 6 | 44.7 |
| [q1OMJ0EoDag](https://www.youtube.com/watch?v=q1OMJ0EoDag) | HybridFitness | squat_correct, squat_kneecave | 2 | 15.8 |
| [3m5PQtWUvlQ](https://www.youtube.com/watch?v=3m5PQtWUvlQ) | IronCircuit | pushup_correct, pushup_hipsag | 2 | 19.6 |
| [vLuhN_glFZ8](https://www.youtube.com/watch?v=vLuhN_glFZ8) | J2FIT | bss_correct | 2 | 22.4 |
| [s1X8e4JFdbE](https://www.youtube.com/watch?v=s1X8e4JFdbE) | Jack Hanrahan Fitness | pushup_correct, pushup_hipsag | 5 | 55.4 |
| [tGgaw0odL0I](https://www.youtube.com/watch?v=tGgaw0odL0I) | Jason Hoang | bss_correct, bss_wrong | 2 | 7.0 |
| [QAQ64hK4Xxs](https://www.youtube.com/watch?v=QAQ64hK4Xxs) | Jeremy Ethier | ohp_archback, ohp_correct | 6 | 68.2 |
| [rBMh3VBgtZs](https://www.youtube.com/watch?v=rBMh3VBgtZs) | KC FITNESS | bss_correct, bss_wrong | 2 | 7.0 |
| [aaedFPjQXsw](https://www.youtube.com/watch?v=aaedFPjQXsw) | Kelly Brown | bss_correct | 2 | 33.3 |
| [hmi8OGC5Wnw](https://www.youtube.com/watch?v=hmi8OGC5Wnw) | Lis Licorini | bss_correct | 1 | 10.8 |
| [dzxnFWdd7gI](https://www.youtube.com/watch?v=dzxnFWdd7gI) | Martha Theirl | bss_correct | 1 | 22.0 |
| [C39qv4Bj95w](https://www.youtube.com/watch?v=C39qv4Bj95w) | Max Euceda | squat_correct | 3 | 9.0 |
| [IlCIfSZra74](https://www.youtube.com/watch?v=IlCIfSZra74) | MensGarage | squat_correct | 1 | 32.0 |
| [JjlzSPg4djc](https://www.youtube.com/watch?v=JjlzSPg4djc) | Michael Elrod-Erickson | squat_correct | 2 | 11.5 |
| [ATt4-rr3_ZU](https://www.youtube.com/watch?v=ATt4-rr3_ZU) | Mobility Doc | bss_correct | 3 | 54.0 |
| [g2CnALo29JY](https://www.youtube.com/watch?v=g2CnALo29JY) | MOVE Athletics | squat_kneecave | 1 | 9.9 |
| [cGnhixvC8uA](https://www.youtube.com/watch?v=cGnhixvC8uA) | NASM | ohp_correct | 1 | 11.3 |
| [J2f24UsF8M0](https://www.youtube.com/watch?v=J2f24UsF8M0) | NiemerGoGo Fitness | bss_correct, bss_wrong | 2 | 33.2 |
| [I7ND5OficOo](https://www.youtube.com/watch?v=I7ND5OficOo) | OPEX Fitness | ohp_correct | 1 | 9.3 |
| [zWwK79JIEo0](https://www.youtube.com/watch?v=zWwK79JIEo0) | Physique Development | ohp_archback, ohp_correct | 2 | 15.3 |
| [nQDNzSEkMRc](https://www.youtube.com/watch?v=nQDNzSEkMRc) | PostureFlow | ohp_archback, ohp_correct | 5 | 37.5 |
| [qg2sRktAUZk](https://www.youtube.com/watch?v=qg2sRktAUZk) | RehabFix | deadlift_correct, deadlift_roundback | 2 | 21.0 |
| [_BfI_7IESm4](https://www.youtube.com/watch?v=_BfI_7IESm4) | Remedial Motion | bss_correct | 1 | 8.0 |
| [KDPFg39RFQM](https://www.youtube.com/watch?v=KDPFg39RFQM) | Remi Sovran | ohp_archback, ohp_correct | 3 | 25.8 |
| [rrcJy4gI9ro](https://www.youtube.com/watch?v=rrcJy4gI9ro) | Rich-Life | bss_correct | 3 | 30.8 |
| [iVJo21Ev3_w](https://www.youtube.com/watch?v=iVJo21Ev3_w) | ridgefit | deadlift_roundback | 1 | 9.5 |
| [9yYlM74TV5Y](https://www.youtube.com/watch?v=9yYlM74TV5Y) | Saif Haquz | deadlift_correct | 1 | 3.3 |
| [b5Q_oWFjmX0](https://www.youtube.com/watch?v=b5Q_oWFjmX0) | Shaina Kuhn | bss_correct, bss_wrong | 3 | 16.1 |
| [nSf14ybyOxI](https://www.youtube.com/watch?v=nSf14ybyOxI) | Sharelle Grant | bss_correct | 6 | 23.7 |
| [ay-0WF5p3rQ](https://www.youtube.com/watch?v=ay-0WF5p3rQ) | ShootHoot Fitness | deadlift_correct, deadlift_roundback | 2 | 21.0 |
| [OPn6pTOehSE](https://www.youtube.com/watch?v=OPn6pTOehSE) | Spartan Strength Camp | deadlift_correct | 1 | 17.0 |
| [Iq1m5L6Nogk](https://www.youtube.com/watch?v=Iq1m5L6Nogk) | Sports Rehab Expert | bss_correct | 3 | 61.4 |
| [0NAm4uGnbe4](https://www.youtube.com/watch?v=0NAm4uGnbe4) | Squat University | bss_correct, bss_wrong | 2 | 14.1 |
| [Yd1grZkAark](https://www.youtube.com/watch?v=Yd1grZkAark) | Squat University | pushup_correct | 3 | 17.4 |
| [e5YZ90U5AXw](https://www.youtube.com/watch?v=e5YZ90U5AXw) | Squat University | squat_kneecave | 2 | 6.4 |
| [Xf9uUYMr51Y](https://www.youtube.com/watch?v=Xf9uUYMr51Y) | STRONG ATHLETE | bss_correct | 1 | 15.4 |
| [p4pZcxBsddA](https://www.youtube.com/watch?v=p4pZcxBsddA) | Testify Strength & Conditioning | deadlift_roundback | 2 | 24.0 |
| [M32T4g1Epdo](https://www.youtube.com/watch?v=M32T4g1Epdo) | Testosterone Nation | pushup_correct, pushup_hipsag | 2 | 21.5 |
| [gyYysc3qWJs](https://www.youtube.com/watch?v=gyYysc3qWJs) | Testosterone Nation | ohp_correct | 1 | 6.2 |
| [jvIVVT89f0s](https://www.youtube.com/watch?v=jvIVVT89f0s) | The Healthy Habit | bss_correct | 1 | 11.5 |
| [U0rgvdu8U28](https://www.youtube.com/watch?v=U0rgvdu8U28) | The Wonder Drop | bss_correct | 4 | 39.0 |
| [48Zg7td3MqQ](https://www.youtube.com/watch?v=48Zg7td3MqQ) | trainwell | bss_correct | 1 | 14.3 |
| [ORsIM6ehtvI](https://www.youtube.com/watch?v=ORsIM6ehtvI) | Zac Cupples | squat_kneecave | 1 | 2.8 |
| [l-eHkDR8WK0](https://www.youtube.com/watch?v=l-eHkDR8WK0) | Zac Cupples | ohp_archback, ohp_correct | 3 | 13.3 |
| [IdERJlKGIRA](https://www.youtube.com/watch?v=IdERJlKGIRA) | Zenith Performance Physical Therapy | deadlift_correct | 3 | 26.0 |
| [TLIABDtfKvY](https://www.youtube.com/watch?v=TLIABDtfKvY) | 라이노스트렝스 | squat_correct | 1 | 7.7 |
| [TuudKLQlIvQ](https://www.youtube.com/watch?v=TuudKLQlIvQ) | 라이노스트렝스 | ohp_correct | 1 | 3.2 |
| [mWG0RoAykvA](https://www.youtube.com/watch?v=mWG0RoAykvA) | 예능한사바리 | bss_correct | 1 | 8.1 |

## Test-only videos

Two public videos cover the classes that could not be recorded. Their channels are not in the table above; they are never used for training or validation (ranges: `test_segments.csv`, `source` = `youtube`).

| Video | Channel | Class | Seconds |
|---|---|---|---|
| [CDC9GNlLEPQ](https://www.youtube.com/watch?v=CDC9GNlLEPQ) | MOVE with Dr. Mike | bss_wrong | 4.6 |
| [KLNPjKJ7zlY](https://www.youtube.com/watch?v=KLNPjKJ7zlY) | Ian molphy Coaching | pushup_hipsag | 9.9 |
