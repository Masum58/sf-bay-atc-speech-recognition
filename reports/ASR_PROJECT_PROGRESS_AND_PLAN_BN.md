# SF Bay ATC Speech Recognition (ASR) প্রকল্প

## কাজের অগ্রগতি, প্রযুক্তিগত বিশ্লেষণ এবং Fine-Tuning পরিকল্পনা

**রিপোর্টের তারিখ:** ২৫ নভেম্বর ২০২৬\
**প্রকল্প:** SF Bay ATC Speech Recognition\
**মডেল:** NVIDIA Parakeet TDT 0.6B v3 এবং Moonshine Small Streaming\
**উদ্দেশ্য:** Interview-তে প্রকল্পের কাজ, সিদ্ধান্ত, সমস্যা এবং পরবর্তী পরিকল্পনা
উপস্থাপন করা।

------------------------------------------------------------------------

## ১. সংক্ষিপ্ত বিবরণ

এই প্রকল্পের লক্ষ্য হলো San Francisco Bay Area-এর Air Traffic Control (ATC)
যোগাযোগের অডিও থেকে স্বয়ংক্রিয়ভাবে speech-to-text করা। এই কাজের জন্য NVIDIA
Parakeet TDT 0.6B v3 এবং Moonshine Small Streaming মডেল পরীক্ষা ও তুলনা
করার পরিকল্পনা রয়েছে।

এখন পর্যন্ত মূল কাজ হয়েছে dataset বোঝা, HDF5 ফাইল পরীক্ষা করা, audio ও
transcript বের করা, dataset-এর quality এবং duplicate পরীক্ষা করা, data
leakage কমানোর জন্য split তৈরি করা এবং Moonshine দিয়ে একটি sample-এর
inference চালানো।

**গুরুত্বপূর্ণ:** এখনো fine-tuning শুরু হয়নি। Moonshine-এর একটি sample-এর WER
যাচাই করা হয়েছে। ৪০০ sample-এর test set তৈরি আছে। পুরো ৪০০ sample-এর
Moonshine evaluation এবং Parakeet baseline এখনো সম্পন্ন হয়নি।

### বর্তমান কাজের অবস্থা

  -----------------------------------------------------------------------
  কাজ                     অবস্থা                   প্রমাণ / মন্তব্য
  ----------------------- ----------------------- -----------------------
  Dataset খুঁজে বের করা     সম্পন্ন                   Hugging Face dataset
                                                  শনাক্ত

  HDF5 structure পরীক্ষা   সম্পন্ন, একটি shard       ৩,৭০৬টি row পরীক্ষা

  Audio extraction        সম্পন্ন, একটি shard       WAV তৈরি

  Basic data validation   সম্পন্ন, একটি shard       Empty audio ও
                                                  transcript পরীক্ষা

  Duplicate audio         সম্পন্ন, একটি shard       ৩,৭০৩ valid record,
  analysis                                        ২,৬৬৩ unique audio

  Transcript conflict     সম্পন্ন, একটি shard       একই audio-র conflicting
  analysis                                        transcript পাওয়া যায়নি

  Leakage-aware split     তৈরি ও পরীক্ষা, একটি     ৮৩ connected component;
                          shard                   আনুমানিক ৭০/১৫/১৫ split

  Train/Validation/Test   তৈরি, একটি shard        ১,৮৬৩ / ৪০০ / ৪০০
  dataset                                         sample

  Moonshine single-sample সম্পন্ন                   Prediction পাওয়া গেছে
  inference                                       

  Single-sample WER       সম্পন্ন                   প্রাথমিক normalization-এ
                                                  ৫৫.৫৬%

  Moonshine full test     বাকি                    Script লেখা হয়েছে;
  evaluation                                      compile ও full run
                                                  নিশ্চিত করা বাকি

  Parakeet baseline       বাকি                    এখনো inference চালানো
                                                  হয়নি

  দুই মডেলের তুলনা          বাকি                    একই test audio-তে
                                                  পরীক্ষা প্রয়োজন

  Fine-tuning             শুরু হয়নি                 Dataset ও evaluation
                                                  আরও যাচাই করতে হবে
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## ২. Dataset কোথা থেকে পাওয়া

**Dataset:** `Lbrusset/SF_bay_voice2traj_dataset`\
**কাজ:** Air Traffic Control (ATC) speech recognition।

Dataset-টি HDF5 shard আকারে দেওয়া হয়েছে। মোট সাতটি shard path শনাক্ত করা
হয়েছে:

1.  `KNUQ-Gnd-Twr/shard_0000.h5`
2.  `KOAK-App/shard_0000.h5`
3.  `KOAK-Gnd-Twr/shard_0000.h5`
4.  `KSFO-App-Combined/shard_0000.h5`
5.  `KSFO-KOAK-Dep/shard_0000.h5`
6.  `KSJC-App-Combined/shard_0000.h5`
7.  `KSJC-Dep/shard_0000.h5`

**কাজের সীমাবদ্ধতা:** এই রিপোর্টে বিস্তারিত inspection এবং preparation করা
হয়েছে শুধু `KOAK-App/shard_0000.h5` ফাইলের ওপর। বাকি ছয়টি shard এখনো এই
workflow-তে সম্পূর্ণ process করা হয়নি। তাই নিচের সংখ্যাগুলো পুরো dataset-এর
নয়, শুধু এই একটি shard-এর।

Dataset-এর license হিসেবে CC-BY-4.0 শনাক্ত করা হয়েছে। Processed data বা
model artifact share করার আগে license-এর attribution requirement যাচাই
করে প্রয়োজনীয় credit দিতে হবে।

------------------------------------------------------------------------

## ৩. HDF5 ফাইলের structure পরীক্ষা

পরীক্ষা করা ফাইল:

`data/raw/KOAK-App/shard_0000.h5`

HDF5-এর ভেতরে পাওয়া dataset-গুলো:

  ------------------------------------------------------------------------
  HDF5 key                Shape / type             অর্থ
  ----------------------- ------------------------ -----------------------
  `waveforms`             `(3706,)`,               Audio waveform
                          variable-length/object   
                          arrays                   

  `metadata_json`         `(3706,)`,               Transcript ও অন্যান্য
                          variable-length/object   metadata
                          data                     

  `trajectories`          `(3706, 14, 7)`, float32 Flight trajectory
                                                   information

  `sample_indices`        `(3706,)`, int32         Sample identifier
  ------------------------------------------------------------------------

প্রতিটি waveform variable-length int16 array হিসেবে সংরক্ষিত। পরীক্ষা করা
audio mono PCM, sample rate ১৬ kHz।

Metadata-তে যেসব field দেখা হয়েছে:

-   `sample_index`, `shard_idx`, `pos_in_shard`
-   `source_frequency`
-   `icao24`, `callsign`
-   `flight_start`, `flight_end`
-   `match_type`, `detected_callsign`
-   `phrase_start`, `phrase_end`, `phrase_duration`
-   `transcription_text`
-   `audio_sample_rate`, `audio_n_samples`
-   Recording ও time information
-   Location এবং trajectory-related information

### সমস্যা: Hugging Face Dataset Viewer / Arrow conversion

Hugging Face Dataset Viewer variable-length waveform data-কে প্রত্যাশিত
Arrow format-এ convert করতে পারেনি। তাই `h5py` ব্যবহার করে সরাসরি HDF5
ফাইল পড়া হয়েছে।

**শেখা:** Dataset Viewer-এ conversion error হলেই মূল HDF5 ফাইল corrupt,
এমন সিদ্ধান্ত নেওয়া যাবে না। আগে source format সরাসরি inspect করতে হবে।

------------------------------------------------------------------------

## ৪. Audio extraction এবং validation

`h5py`, NumPy এবং audio-writing tools ব্যবহার করে HDF5 থেকে waveform ও
transcript বের করার workflow তৈরি করা হয়েছে।

পরীক্ষা করা shard-এর ফলাফল:

  পরীক্ষা                          ফলাফল
  ------------------------- -----------
  মোট HDF5 row                    ৩,৭০৬
  Empty audio record                  ৩
  Empty transcript record             ০
  Valid audio record              ৩,৭০৩
  Sample rate                 ১৬,০০০ Hz
  Channel                          Mono

### FFmpeg-সংক্রান্ত সমস্যা

একটি তৈরি করা WAV ফাইল macOS-এর `afplay` দিয়ে সরাসরি চালানো যায়নি। যদিও
file header-এ mono, 16-bit PCM, 16 kHz দেখা গিয়েছিল। FFmpeg দিয়ে একটি
copy re-encode করার পর সেটি play করা গেছে।

ব্যবহৃত command:

``` bash
ffmpeg -y -i data/processed/audio/sample_000000.wav \
  -ac 1 -ar 16000 -c:a pcm_s16le \
  /tmp/test_audio.wav
```

এটি playback compatibility-এর workaround ছিল। একটি sample-এর এই সমস্যা
থেকে সব WAV corrupt ছিল, এমন দাবি করা যাবে না।

### Manual listening

কিছু audio sample শুনে transcript-এর সঙ্গে মিল পরীক্ষা করা হয়েছে। আগের একটি
check-এ প্রথম পাঁচটি sample-এর audio ও transcript মিলে গেছে বলে নিশ্চিত করা
হয়েছিল। ২০টি sample-এর manual audit করার workflow-ও তৈরি করা হয়েছে।

**সীমাবদ্ধতা:** সব ২০টি sample শুনে audit সম্পন্ন হয়েছে, এমন প্রমাণ এখনো নেই।
তাই interview-তে "২০টি sample-এর manual audit passed" বলা যাবে না।

------------------------------------------------------------------------

## ৫. Data quality, duplicate এবং transcript consistency

পরীক্ষা করা shard-এর ৩,৭০৩টি valid record বিশ্লেষণ করা হয়েছে।

  Metric                                       ফলাফল
  ------------------------------------------ -------
  Valid records                                ৩,৭০৩
  Unique audio recordings                      ২,৬৬৩
  Duplicate audio groups                         ৬৮৪
  অতিরিক্ত duplicate occurrence                 ১,০৪০
  Candidate flight groups                        ১৯০
  একই audio-র conflicting transcript group         ০

Audio duplicate শনাক্ত করার জন্য sample rate এবং waveform bytes থেকে
content hash তৈরি করা হয়েছে। কারণ metadata row আলাদা হলেও একই audio
একাধিকবার থাকতে পারে।

### Duplicate কেন গুরুত্বপূর্ণ?

একই audio যদি train এবং test দুই জায়গায় থাকে, তাহলে test score বাস্তবের
চেয়ে ভালো দেখাতে পারে। কারণ model training-এর সময় একই recording দেখে
থাকতে পারে।

এই ঝুঁকি কমাতে শুধু random row-level split ব্যবহার করা হয়নি।

### Flight metadata পরীক্ষা

পরীক্ষা করা shard-এ:

-   Valid sample index: ৩,৭০৬
-   Missing `icao24`: ০
-   Missing `flight_start`: ০
-   দুই field-ই missing: ০

এই field-গুলো থাকায় candidate flight group তৈরি করা সম্ভব হয়েছে।

### Transcript conflict

সংশোধিত analysis-এ একই audio hash-এর জন্য conflicting transcript পাওয়া
যায়নি।

আগের একটি analysis-এ HDF5 row position এবং `sample_index` গুলিয়ে ফেলা
হয়েছিল। সেটি সংশোধন করে আবার analysis করা হয়েছে। রিপোর্টে সংশোধিত ফলাফল
ব্যবহার করা হয়েছে।

------------------------------------------------------------------------

## ৬. Leakage-aware Train/Validation/Test split

সাধারণ random split করলে duplicate audio train, validation এবং test-এ
ছড়িয়ে যেতে পারে। শুধু flight-level split করলেও সমস্যা হতে পারে, কারণ একই
audio একাধিক flight key-এর সঙ্গে যুক্ত থাকতে পারে।

তাই নিচের পদ্ধতি ব্যবহার করা হয়েছে:

1.  Valid record চিহ্নিত করা।
2.  Audio waveform hash করে identical recording শনাক্ত করা।
3.  `(icao24, flight_start)` ব্যবহার করে candidate flight group তৈরি করা।
4.  একই audio যেসব flight group-এ আছে, সেগুলো connect করা।
5.  Union-Find পদ্ধতিতে connected component বের করা।
6.  পুরো connected component-কে একই split-এ রাখা।
7.  Audio hash এবং flight group split-এর মধ্যে cross করছে কি না যাচাই
    করা।

এই analysis-এ ৮৩টি connected component পাওয়া গেছে।

### Split simulation-এর ফলাফল

৫০০টি trial চালিয়ে greedy assignment simulation থেকে পাওয়া ফলাফল:

  Split          Unique audio   Raw records   Unique audio অনুযায়ী অনুপাত
  ------------ -------------- ------------- ---------------------------
  Train                 ১,৮৬৩         ২,৭৩৯                      ৬৯.৯৬%
  Validation              ৪০০           ৫০৮                      ১৫.০২%
  Test                    ৪০০           ৪৫৬                      ১৫.০২%
  **মোট**           **২,৬৬৩**     **৩,৭০৩**                    **১০০%**

Simulation-এ পাওয়া গেছে:

-   Audio duplicate leakage: ০
-   Flight leakage: ০
-   Detected cross-split leakage নেই

এরপর preparation script দিয়ে cleaned dataset তৈরি করা হয়েছে।

**গুরুত্বপূর্ণ সীমাবদ্ধতা:** এই split শুধু একটি shard-এর জন্য। Exact group
assignment-গুলো reusable, versioned manifest হিসেবে সংরক্ষণ করা হয়নি।
Final experiment-এর জন্য sample ID, audio hash, group ID এবং split
label-সহ manifest save করা প্রয়োজন।

------------------------------------------------------------------------

## ৭. Prepared dataset-এর output

Preparation workflow থেকে তৈরি হয়েছে:

``` text
data/processed/cleaned/
├── audio/
├── train.csv
├── validation.csv
└── test.csv
```

CSV-তে থাকা column:

-   `sample_index`
-   `audio_file`
-   `transcript`
-   `callsign`
-   `source_frequency`
-   `sample_rate`
-   `duration_seconds`
-   `audio_hash`

Split অনুযায়ী sample:

  Split          Unique sample
  ------------ ---------------
  Train                  ১,৮৬৩
  Validation               ৪০০
  Test                     ৪০০
  **মোট**            **২,৬৬৩**

Verification script-এর ফলাফল:

-   ২,৬৬৩টি unique audio file যাচাই হয়েছে।
-   Split-এর মধ্যে duplicate audio পাওয়া যায়নি।
-   ওই verification check-এ file integrity error পাওয়া যায়নি।

এই check file integrity ও split যাচাই করে। এটি সব transcript-এর
linguistic correctness, audio quality বা পুরো dataset training-ready
প্রমাণ করে না।

------------------------------------------------------------------------

## ৮. Moonshine Small Streaming দিয়ে Baseline ASR

প্রথম baseline হিসেবে **Moonshine Small Streaming** পরীক্ষা করা হয়েছে।

Project virtual environment-এ `moonshine-voice` version 0.1.6 install
করা হয়েছে। Model download এবং load সফল হয়েছে।

ব্যবহৃত architecture:

`ModelArch.SMALL_STREAMING`

Inference workflow:

1.  `soundfile` দিয়ে WAV পড়া।
2.  Audio float32 হিসেবে load করা।
3.  Mono কি না পরীক্ষা করা।
4.  Audio value `[-1.0, 1.0]` range-এ clip করা।
5.  Waveform Python list-এ convert করা।
6.  `transcribe_without_streaming` call করা।
7.  Model prediction সংগ্রহ করা।

একটি sample সফলভাবে transcribe হয়েছে।

### একটি sample-এর ফলাফল

Audio:

`data/processed/audio/sample_000000.wav`

HDF5 metadata থেকে পাওয়া Reference transcript:

``` text
110, vector sequence, maintain 5,000 105,000, south of 456
```

Moonshine prediction:

``` text
[0.00s] 110, that's your sequence, maintain 5,000.
[3.01s] 110-500-456.
```

প্রাথমিক token normalization-এর পর:

  Metric               ফলাফল
  ----------------- --------
  Reference token          ৯
  মোট edit error           ৫
  Sample WER          ৫৫.৫৬%

WER formula:

\[ WER = `\frac{S + D + I}{N}`{=tex} `\times 100`{=tex} \]

এখানে:

-   `S` = Substitution, একটি শব্দের বদলে অন্য শব্দ
-   `D` = Deletion, reference-এর শব্দ বাদ পড়া
-   `I` = Insertion, অতিরিক্ত শব্দ যোগ হওয়া
-   `N` = Reference-এর মোট শব্দ

**ব্যাখ্যা:** এটি একটি sample-এর ফলাফল। একটি sample দিয়ে model-এর সামগ্রিক
performance নির্ধারণ করা যাবে না।

### WER normalization নিয়ে সতর্কতা

প্রথম sample-এর ক্ষেত্রে lowercase, punctuation removal, সংখ্যার মধ্যে comma
removal এবং hyphen split করা হয়েছে। Full evaluation script-এর
normalization function-ও final করার আগে পরীক্ষা করতে হবে।

ATC speech-এর জন্য বিশেষভাবে সতর্ক থাকতে হবে:

-   Callsign
-   Frequency এবং decimal value
-   Altitude ও heading
-   Numeric group
-   Hyphen দিয়ে লেখা বা spoken number sequence
-   Aviation phraseology

দুটি আলাদা spoken number form-কে একই text-এ convert করা যাবে না, যদি না
normalization policy স্পষ্টভাবে নির্ধারণ করে এবং সব model ও reference-এর
ক্ষেত্রে একইভাবে প্রয়োগ করা হয়।

------------------------------------------------------------------------

## ৯. বর্তমান Evaluation pipeline-এর অবস্থা

`scripts/evaluate_moonshine.py` নামে একটি script লেখা হয়েছে। এর কাজ:

-   `data/processed/cleaned/test.csv` পড়া।
-   Moonshine model একবার load করা।
-   একটির পর একটি test audio process করা।
-   Reference এবং prediction save করা।
-   প্রতিটি sample-এর edit distance ও WER হিসাব করা।
-   `results/moonshine_test_predictions.csv`-এ ফলাফল রাখা।
-   প্রতিটি sample-এর পর result save করা, যাতে মাঝপথে বন্ধ হলে আবার চালানো
    যায়।
-   Aggregate WER দেখানো।

Test CSV পরীক্ষা করে দেখা হয়েছে যে এতে ৪০০টি row এবং প্রয়োজনীয়
`audio_file`, `transcript` column আছে।

**রিপোর্ট তৈরির সময়কার অবস্থা:** Script লেখা হয়েছে, কিন্তু
`python -m py_compile scripts/evaluate_moonshine.py` সফল হয়েছে এবং ৪০০
sample-এর full run শেষ হয়েছে, এমন output এখনো পাওয়া যায়নি। তাই aggregate
Moonshine test WER এখনো জানা নেই।

Full run-এর আগে যাচাই করতে হবে:

1.  Script compile হয় কি না।
2.  সব audio path পাওয়া যায় কি না।
3.  Moonshine output সঠিকভাবে extract হচ্ছে কি না।
4.  Timestamp prediction text-এর মধ্যে ঢুকে যাচ্ছে কি না।
5.  WER alignment এবং S/D/I count সঠিক কি না।
6.  Normalization একাধিক example-এ পরীক্ষা করা হয়েছে কি না।
7.  Failed sample log হচ্ছে কি না এবং aggregate result-এ failure count
    দেখানো হচ্ছে কি না।

------------------------------------------------------------------------

## ১০. Moonshine বনাম Parakeet model comparison পরিকল্পনা

তুলনা করার উদ্দেশ্য:

1.  Moonshine Small Streaming
2.  NVIDIA Parakeet TDT 0.6B v3

দুই model-কে একই test audio, একই reference transcript এবং একই
normalization policy ব্যবহার করে পরীক্ষা করতে হবে।

### যেসব metric সংগ্রহ করা উচিত

  Metric                         কেন প্রয়োজন
  ------------------------------ -------------------------------------------------------------
  Aggregate WER                  সামগ্রিক word-level error
  CER                            Character-level error; নাম ও alphanumeric text-এর জন্য সহায়ক
  Callsign accuracy              ATC-তে callsign গুরুত্বপূর্ণ
  Number/frequency accuracy      Aviation instruction-এর জন্য গুরুত্বপূর্ণ
  Per-sample latency             প্রতিটি audio transcribe করতে সময়
  Real-time factor (RTF)         Inference time ÷ audio duration
  Failure rate                   যেসব audio process করা যায়নি
  Peak memory / hardware usage   Deployment feasibility

### Fair comparison-এর নিয়ম

-   একই ৪০০টি test audio ব্যবহার করতে হবে।
-   প্রতিটি audio-র জন্য একই reference রাখতে হবে।
-   একই normalization policy প্রয়োগ করতে হবে।
-   Model version এবং inference setting লিখে রাখতে হবে।
-   Test set দিয়ে model tuning করা যাবে না।
-   Model selection ও tuning-এর জন্য validation set ব্যবহার করতে হবে।
-   Test result আলাদা রাখতে হবে, যতক্ষণ না evaluation configuration স্থির
    হয়।

**Parakeet-এর অবস্থা:** এখনো Parakeet inference বা baseline score পাওয়া
যায়নি। Controlled comparison ছাড়া কোন model ভালো, তা দাবি করা যাবে না।

------------------------------------------------------------------------

## ১১. যেসব সমস্যা হয়েছে এবং কীভাবে সামলানো হয়েছে

  -----------------------------------------------------------------------
  সমস্যা                   প্রভাব                   সমাধান / বর্তমান অবস্থা
  ----------------------- ----------------------- -----------------------
  Hugging Face Viewer     Viewer-এ dataset দেখা   `h5py` দিয়ে সরাসরি HDF5
  variable-length         যায়নি                   পড়া
  waveform convert করতে                           
  পারেনি                                          

  Variable-length         প্রতিটি record আলাদাভাবে HDF5 থেকে waveform
  waveform array          handle করতে হয়েছে       entry পড়া

  কিছু empty audio record  Training-এর জন্য invalid পরীক্ষিত shard-এ ৩টি
                          sample                  empty audio বাদ

  Duplicate audio         Train/test leakage-এর   Hash-based duplicate
                          ঝুঁকি                     detection ও
                                                  connected-component
                                                  grouping

  Transcript conflict-এর  Supervision ambiguous   Corrected analysis-এ
  সম্ভাবনা                 হতে পারে                identical audio-র
                                                  conflicting transcript
                                                  পাওয়া যায়নি

  Row position ও          ভুল audio-র সঙ্গে         `sample_indices` array
  `sample_index` গুলিয়ে    transcript যুক্ত হতে পারত search করে সঠিক row বের
  ফেলা                                            করা

  একটি WAV `afplay`-এ     Manual listening আটকে   FFmpeg দিয়ে copy
  play হয়নি               গিয়েছিল                 re-encode করা

  Mac hardware limitation বড় model training সীমিত Mac-এ inspection ও
                          হতে পারে                lightweight inference;
                                                  training-এর জন্য উপযুক্ত
                                                  GPU বিবেচনা

  Number formatting-এর    Evaluation misleading   ATC-aware normalization
  কারণে WER বদলে যেতে     হতে পারে                policy নির্ধারণ করতে হবে
  পারে                                            

  শুধু একটি shard process   পুরো dataset-এর          বাকি ছয়টি shard process
  হয়েছে                   প্রতিনিধিত্ব করে না       করতে হবে
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## ১২. Fine-tuning-এর আগে কী কী বাকি

Dataset ও evaluation pipeline যাচাই না করে fine-tuning শুরু করলে compute
নষ্ট হতে পারে এবং ভুল result পাওয়া যেতে পারে।

### Phase A: Baseline evaluation শেষ করা

-   [ ] `python -m py_compile scripts/evaluate_moonshine.py` চালানো।
-   [ ] Syntax বা runtime error থাকলে ঠিক করা।
-   [ ] ৪০০টি test sample-এ Moonshine চালানো।
-   [ ] Failed sample ও missing audio path পরীক্ষা করা।
-   [ ] Representative prediction manual review করা।
-   [ ] Independent implementation বা `jiwer` দিয়ে aggregate WER যাচাই
    করা।
-   [ ] Normalization rule লিখে final করা।
-   [ ] Per-sample result ও aggregate metric save করা।

### Phase B: Parakeet baseline তৈরি

-   [ ] Compatible Parakeet inference environment ও package version
    নির্ধারণ।
-   [ ] Model-এর audio format ও inference requirement যাচাই।
-   [ ] একই test sample-এ Parakeet চালানো।
-   [ ] Prediction, latency, error ও hardware information save করা।
-   [ ] একই evaluation code দিয়ে দুই model তুলনা করা।

### Phase C: সম্পূর্ণ dataset process করা

-   [ ] বাকি ছয়টি HDF5 shard download ও inspect করা।
-   [ ] সব shard-এর schema একই কি না যাচাই।
-   [ ] Empty audio, empty transcript, sample rate, duration, clipping ও
    malformed record পরীক্ষা।
-   [ ] সব shard মিলিয়ে global duplicate detection করা।
-   [ ] Identical audio-র transcript conflict globalভাবে পরীক্ষা।
-   [ ] Global flight/audio connected component তৈরি।
-   [ ] Reproducible global train/validation/test manifest তৈরি।
-   [ ] Split-এর মধ্যে duplicate audio বা flight group leakage নেই নিশ্চিত
    করা।
-   [ ] Test data training ও tuning থেকে আলাদা রাখা।

### Phase D: Label ও domain evaluation উন্নত করা

-   [ ] বিভিন্ন group থেকে sample নিয়ে manual review করা।
-   [ ] Callsign, frequency, heading, altitude এবং numeric
    instruction-কে অগ্রাধিকার দেওয়া।
-   [ ] Dataset transcript-এর convention বোঝা।
-   [ ] Punctuation ও number formatting strictভাবে score হবে নাকি
    normalize হবে, তা ঠিক করা।
-   [ ] Raw reference text এবং normalized evaluation text আলাদা রাখা।
-   [ ] Callsign ও numeric entity-র জন্য আলাদা metric তৈরি করা।

------------------------------------------------------------------------

## ১৩. Fine-tuning strategy

Full dataset, split manifest এবং evaluation pipeline যাচাই হওয়ার পর
fine-tuning শুরু করা উচিত।

### Step 1: নির্ভরযোগ্য baseline তৈরি

Training-এর আগে fixed test set-এ pretrained model-এর performance record
করতে হবে। Validation performance, latency এবং failure rate-ও রাখতে হবে।
এতে fine-tuning সত্যিই উন্নতি করেছে কি না বোঝা যাবে।

### Step 2: Model fine-tuning support যাচাই

সব inference package training support করে, এমন ধরে নেওয়া যাবে না।

-   Moonshine-এর ইনস্টল করা inference package model load ও run করতে পারে।
    কিন্তু শুধু এটুকু দিয়ে package-টি supported fine-tuning workflow দেয়, তা
    প্রমাণ হয় না।
-   Parakeet TDT 0.6B v3 NVIDIA NeMo ecosystem-এর সঙ্গে সম্পর্কিত। Training
    শুরু করার আগে নির্দিষ্ট checkpoint, training recipe, framework version,
    tokenizer এবং supported fine-tuning procedure-এর বর্তমান
    documentation যাচাই করতে হবে।

### Step 3: Training manifest তৈরি

Reproducible manifest-এ অন্তত রাখতে হবে:

-   `sample_id`
-   `audio_path`
-   `transcript`
-   `split`
-   `audio_hash`
-   `flight_group_id`
-   `duration_seconds`
-   `sample_rate`

Original transcript অপরিবর্তিত রাখতে হবে। Normalized transcript দরকার হলে
আলাদা field-এ রাখতে হবে।

### Step 4: Audio ও label যাচাই

Training-এর আগে:

-   সব audio file পড়া যাচ্ছে কি না।
-   Model-এর প্রয়োজনীয় sample rate ও channel format ঠিক আছে কি না।
-   Empty বা অস্বাভাবিক ছোট audio আছে কি না।
-   Clipping, silence ও amplitude সমস্যা আছে কি না।
-   Transcript সঠিক audio-র সঙ্গে যুক্ত কি না।
-   Number ও callsign transcription যাচাই।
-   অনিশ্চিত label-এর জন্য লিখিত policy অনুযায়ী বাদ দেওয়া বা সংশোধন করা।

### Step 5: ছোট experiment দিয়ে শুরু

শুরুতেই বড় ও ব্যয়বহুল training run করা উচিত নয়।

-   Pipeline যাচাই করতে ছোট subset ব্যবহার।
-   Loss কমছে এবং gradient update হচ্ছে কি না দেখা।
-   Pipeline sanity test হিসেবে ছোট subset-এ model overfit করতে পারে কি
    না দেখা।
-   অল্প training step-এর পর validation চালানো।
-   Checkpoint ও configuration save করা।
-   GPU memory, training time ও throughput track করা।

### Step 6: Controlled fine-tuning

ছোট experiment সফল হলে:

-   শুধু train split দিয়ে training।
-   Validation দিয়ে checkpoint selection ও hyperparameter সিদ্ধান্ত।
-   Test data untouched রাখা।
-   Fine-tuned checkpoint-কে original pretrained checkpoint-এর সঙ্গে
    তুলনা।
-   একই normalization ও metric ব্যবহার।
-   সম্ভব হলে category অনুযায়ী performance report করা।

### Step 7: Regression পর্যবেক্ষণ

Fine-tuning ATC vocabulary উন্নত করলেও general speech recognition বা অন্য
accent-এ performance খারাপ করতে পারে। তাই পরীক্ষা করতে হবে:

-   Overall WER ও CER
-   Callsign ও numeric accuracy
-   Airport/frequency/source group অনুযায়ী performance
-   Audio duration ও noise condition অনুযায়ী performance
-   Latency ও memory
-   প্রয়োজন হলে general-domain regression

------------------------------------------------------------------------

## ১৪. Hardware এবং deployment বিবেচনা

বর্তমান development machine হলো Apple Silicon-ভিত্তিক MacBook Air, ৮ GB
RAM।

এই machine-এ যেসব কাজ করা বাস্তবসম্মত:

-   HDF5 inspection
-   Dataset metadata analysis
-   Audio extraction ও validation
-   Lightweight inference experiment
-   Script development ও evaluation orchestration

সম্ভাব্য সীমাবদ্ধতা:

-   বড় model training-এর জন্য memory বা compute যথেষ্ট নাও হতে পারে।
-   NVIDIA NeMo workflow-তে সাধারণত compatible NVIDIA GPU/CUDA
    environment প্রয়োজন হয়।
-   প্রকৃত requirement নির্ভর করবে checkpoint, precision, batch size,
    sequence length এবং training recipe-এর ওপর।

প্রস্তাবিত পদ্ধতি:

1.  Local machine-এ data preparation ও lightweight baseline শেষ করা।
2.  Exact training recipe এবং model support যাচাই।
3.  ছোট trial দিয়ে GPU memory requirement বোঝা।
4.  Local hardware যথেষ্ট না হলে compatible rented বা managed NVIDIA GPU
    ব্যবহার।
5.  Reproducibility-এর জন্য data manifest, code, config এবং experiment
    log version control-এ রাখা।

Model recipe ও dataset duration জানা ছাড়া GPU instance বা training cost
চূড়ান্ত করা উচিত নয়।

------------------------------------------------------------------------

## ১৫. Reproducibility এবং Project organization

প্রস্তাবিত project structure:

``` text
sf-bay-asr-project/
├── data/
│   ├── raw/
│   └── processed/
│       └── cleaned/
├── scripts/
│   ├── extract_audio.py
│   ├── validate_dataset.py
│   ├── analyze_dataset.py
│   ├── analyze_flights.py
│   ├── check_audio_duplicates.py
│   ├── analyze_transcript_conflicts.py
│   ├── simulate_group_split.py
│   ├── prepare_dataset.py
│   ├── test_moonshine.py
│   └── evaluate_moonshine.py
├── results/
│   ├── moonshine_test_predictions.csv
│   └── experiment_summary.json
├── reports/
│   └── ASR_PROJECT_PROGRESS_AND_PLAN_BN.md
└── README.md
```

এটি প্রস্তাবিত structure; তালিকার প্রতিটি file বা result বর্তমানে আছে, এমন
দাবি নয়।

Reproducibility-এর জন্য record করতে হবে:

-   Git commit hash
-   Python ও package version
-   Model checkpoint/version
-   Dataset shard identifier
-   Split manifest version/hash
-   Normalization code version
-   Evaluation command ও date
-   Hardware এবং inference setting

বড় raw audio dataset, model weight, credential বা API key Git-এ commit
করা যাবে না। উপযুক্ত storage ব্যবহার করতে হবে এবং secret source control-এর
বাইরে রাখতে হবে।

------------------------------------------------------------------------

## ১৬.  কীভাবে project explain করবে


### ১. Problem statement

"আমি real-world aviation communication audio নিয়ে ATC speech recognition
project-এ কাজ করছি। লক্ষ্য হলো pretrained ASR model evaluate করা এবং
domain-specific fine-tuning-এর আগে reliable dataset ও evaluation
pipeline তৈরি করা।"

### ২. Dataset বোঝা

"Source dataset HDF5 shard আকারে ছিল। আমি waveform ও metadata structure
inspect করেছি এবং দেখেছি waveform variable-length array হিসেবে রাখা।
`h5py` দিয়ে data read করে audio ও reference transcript extract করেছি।"

### ৩. Data quality

"আমি যে KOAK-App shard পরীক্ষা করেছি, সেখানে ৩,৭০৬টি row ছিল, যার মধ্যে
৩টি empty audio record। ৩,৭০৩টি valid record থেকে ২,৬৬৩টি unique audio
recording পেয়েছি। Duplicate recording থাকায় leakage-aware split গুরুত্বপূর্ণ
ছিল।"

### ৪. Data leakage prevention

"আমি candidate flight group তৈরি করেছি এবং একই audio hash share করা
flight group-গুলো connect করেছি। Connected component ব্যবহার করে linked
recording একই split-এ রেখেছি। একটি shard-এর split-এ ১,৮৬৩ train, ৪০০
validation এবং ৪০০ test audio sample পেয়েছি। কোনো detected
duplicate-audio বা flight-group leakage পাওয়া যায়নি।"

### ৫. Baseline work

"আমি Moonshine Small Streaming install করে একটি sample-এ inference
চালিয়েছি। HDF5 metadata থেকে reference transcript নিয়েছি এবং initial
normalization policy-তে sample-level WER ৫৫.৫৬% পেয়েছি।"

Moonshine evaluation সম্পন্ন হয়েছে। এখন একটি গুরুত্বপূর্ণ বিষয় পাওয়া গেছে।
100.77%
Aggregate Word Error Rate (WER)

400
Total test samples

400
Successful samples

5,425
Reference words

5,467
Edit errors


0 failed samples

১. 100.77% WER মানে কী?
WER-এর formula:
\[
WER = \frac{S+D+I}{N}\times100
\]

- S = Substitution: ভুল শব্দ দিয়ে প্রতিস্থাপন।
- D = Deletion: Reference-এর শব্দ বাদ পড়া।
- I = Insertion: অতিরিক্ত শব্দ তৈরি হওয়া।
- N = Reference-এর মোট শব্দ।

### ৬. বর্তমান অবস্থা ও পরবর্তী কাজ

"পুরো test-set evaluation এবং Parakeet comparison এখনো শেষ হয়নি। পরবর্তী
ধাপে ৪০০ sample-এর Moonshine evaluation শেষ করব, একই test set-এ Parakeet
চালাব, বাকি shard process করব এবং global split যাচাই করার পর supported
fine-tuning recipe নিশ্চিত করব।"



------------------------------------------------------------------------

## ১৭. এখনই যে কাজগুলো করতে হবে

এই ক্রমে এগোনো ভালো:

1.  Evaluation script compile হয় কি না নিশ্চিত করা।
2.  ৪০০ sample-এর Moonshine test evaluation চালানো।
3.  Output CSV এবং failed sample পরীক্ষা।
4.  Aggregate WER ও normalization যাচাই।
5.  একই test set-এ Parakeet চালানো।
6.  Model quality ও latency তুলনা।
7.  বাকি shard process করে global leakage-aware split তৈরি।
8.  Fine-tuning-এর supported recipe নিশ্চিত করা।
9.  Training pipeline-এর ছোট sanity experiment চালানো।
10. Data ও evaluation pipeline স্থিতিশীল হলে fine-tuning শুরু করা।

------------------------------------------------------------------------

## ১৮. চূড়ান্ত Project Status

২৫ নভেম্বর ২০২৬ পর্যন্ত এই project-এ dataset discovery, একটি shard-এর HDF5
inspection, audio/transcript extraction, data-quality ও duplicate
analysis, leakage-aware one-shard split এবং Moonshine-এর initial
inference ও sample-level WER check সম্পন্ন হয়েছে। তৈরি করা one-shard test
set-এ ৪০০টি unique sample আছে।

এখনো বাকি রয়েছে full test-set baseline evaluation, Parakeet
benchmarking, বাকি ছয়টি shard process করা, global split তৈরি, final
normalization ও label validation এবং model-specific fine-tuning
preparation।

**এই পর্যায়ের সবচেয়ে গুরুত্বপূর্ণ অর্জন কোনো বড় model score নয়। বরং raw dataset
বোঝা, data quality পরীক্ষা করা, leakage কমানোর workflow তৈরি করা এবং
কাজের সীমাবদ্ধতা পরিষ্কারভাবে শনাক্ত করা।**



**noisy ATC transcription accuracy, eita er jonno ki kora jaite pare**

Noisy ATC (Air Traffic Control) transcription accuracy বাড়ানোর জন্য আমাদের সাধারণ ASR-এর মতো শুধু model fine-tune করলে হবে না। ATC audio-তে কিছু বিশেষ সমস্যা আছে:

আমাদের ASR Research-এর জন্য কেন গুরুত্বপূর্ণ?
আমরা noisy ATC audio নিয়ে কাজ করছি। যদি কোনো audio-তে:
- Background noise থাকে,
- Voice খুব low volume হয়,
- Speech-এর মাঝখানে দীর্ঘ বিরতি থাকে,
তাহলে ASR model ভুল transcription দিতে পারে।

তবে মনে রেখো, RMS বেশি মানেই speech ভালো, আর RMS কম মানেই speech খারাপ নয়।

Pilot এবং controller-এর কথা একসঙ্গে বা overlapping হতে পারে।

Radio static, background noise এবং signal distortion থাকে।

Callsign, frequency, altitude, runway, heading এবং সংখ্যা ভুল শোনার ঝুঁকি বেশি।

ATC-তে একই শব্দের ভুল transcription-ও operationally গুরুত্বপূর্ণ হতে পারে।

আমাদের SF Bay ATC project-এর জন্য আমি নিচের পদ্ধতিগুলো recommend করব।

১. Audio preprocessing


প্রথমে audio পরিষ্কার করার চেষ্টা করতে হবে।

Technique

কাজ

Band-pass filtering

অপ্রয়োজনীয় low/high frequency noise কমানো

Noise reduction

Background static কমানো

Volume normalization

Audio volume সমান করা

Clipping detection

Audio কেটে যাওয়া বা distortion শনাক্ত করা

VAD

যেখানে speech নেই, সেই অংশ শনাক্ত করা

গুরুত্বপূর্ণ: ATC audio সাধারণত radio frequency সীমাবদ্ধতার কারণে এমনিতেই narrow-band। তাই অতিরিক্ত denoising করলে speech information হারিয়ে যেতে পারে। Original audio এবং processed audio দুটোতেই model পরীক্ষা করতে হবে।

২. ATC-specific fine-tuning
এটি আমাদের সবচেয়ে গুরুত্বপূর্ণ কাজগুলোর একটি।

আমরা Parakeet এবং Moonshine-এর baseline WER বের করার পর ATC dataset দিয়ে fine-tuning পরীক্ষা করব।

Fine-tuning-এর সময় বিশেষ গুরুত্ব দিতে হবে:

Callsign: UAL123, SWA456

Altitude: 5000, 10500

Heading: 270

Frequency: 119.5

Runway: 28R

ATC phrases: cleared for takeoff, maintain, contact departure

এতে model সাধারণ English-এর পাশাপাশি aviation terminology শিখতে পারবে।

৩. ATC-specific text normalization
ASR output অনেক সময় এমন হতে পারে:

Reference: maintain five thousand

Prediction: maintain 5000

দুটোর অর্থ একই, কিন্তু সাধারণ WER calculation-এ এগুলো আলাদা হতে পারে।

তাই আমাদের normalization system তৈরি করতে হবে।

উদাহরণ:

Original

Normalized

five thousand

5000

five zero zero zero

5000

5,000

5000

one nineteen point five

119.5

তবে সব ক্ষেত্রে শব্দকে সংখ্যায় রূপান্তর করা নিরাপদ নয়। ATC context অনুযায়ী normalization করতে হবে।

৪. ATC vocabulary ও context correction
আমরা একটি aviation vocabulary তৈরি করতে পারি।

উদাহরণ:

ATC_TERMS = [
    "cleared for takeoff",
    "maintain",
    "flight level",
    "contact departure",
    "squawk",
    "runway",
    "heading",
    "altitude",
    "traffic",
    "roger"
]

ASR output-এর পরে aviation context ব্যবহার করে সম্ভাব্য ভুল শনাক্ত করা যাবে।

তবে একটি গুরুত্বপূর্ণ বিষয়: শুধু vocabulary matching দিয়ে ভুল শব্দ স্বয়ংক্রিয়ভাবে পরিবর্তন করা উচিত নয়। এতে model-এর ভুল আরও বাড়তে পারে। Correction-এর আগে confidence এবং context যাচাই করতে হবে।

৫. Noise augmentation দিয়ে training
Speech Commands — OpenSeq2Seq 0.2 documentation

Fine-tuning dataset-এ বিভিন্ন ধরনের noise যোগ করে model-কে noisy audio-তে train করা যায়।

যেমন:

Radio static

White noise

Background speech

Signal distortion

Volume variation

এটিকে বলা হয় Noise Augmentation।

উদাহরণ:

Original ATC Audio
       |
       v
Noise Augmentation
       |
       v
Noisy ATC Audio
       |
       v
Fine-tuned ASR Model
       |
       v
Improved Noisy Audio Recognition
তবে synthetic noise যেন বাস্তব ATC radio noise-এর মতো হয়, সেটি নিশ্চিত করতে হবে।

৬. আমাদের project-এর জন্য recommended workflow
আমি এই order-এ কাজ করতে বলব:

Baseline Evaluation

Parakeet ও Moonshine দিয়ে একই 400 test sample evaluate করা।

Error Analysis

কোন শব্দ, callsign, number বা frequency বেশি ভুল হচ্ছে তা বের করা।

Audio Preprocessing Experiment

Original বনাম denoised audio compare করা।

Noise Augmentation

Training audio-তে realistic radio noise যোগ করা।

ATC Fine-tuning

Training split দিয়ে model fine-tune করা।

Final Evaluation

একই untouched test set দিয়ে baseline ও fine-tuned model compare করা।

৭. Accuracy কীভাবে measure করব?
শুধু WER দেখলে হবে না। আমাদের কয়েকটি metric রাখা উচিত।

Metric

কী measure করবে

WER

Overall word recognition error

CER

Character-level error

Callsign Accuracy

Callsign সঠিক শনাক্ত হচ্ছে কি না

Number Accuracy

Altitude, heading, frequency সঠিক কি না

RTF

Audio processing speed

Latency

Transcription করতে কত সময় লাগছে


আমাদের লক্ষ্য হলো তিনটি প্রশ্নের উত্তর বের করা:
1. Audio-তে কতটা noise আছে?
2. Moonshine কোথায় ভুল করছে?
3. কীভাবে transcription accuracy বাড়ানো যায়?

Audio কীভাবে দেখতে হয়

Waveform এবং Spectrogram বোঝা।

result -
Audio পরীক্ষার ফলাফল
বিষয়	ফলাফল	অর্থ
Sample rate	16,000 Hz	ASR-এর জন্য উপযুক্ত
Duration	12.33 seconds	Audio প্রায় ১২ সেকেন্ড
Peak volume	1.0	সর্বোচ্চ সীমায় পৌঁছেছে
Average volume	0.133	গড় শব্দের মাত্রা
Clipped samples	3	মাত্র ৩টি sample সর্বোচ্চ সীমায় পৌঁছেছে

wabedorm result- 
Waveform কী বলছে?
Waveform হলো শব্দের ওঠানামার ছবি।
০ থেকে ২.৭ সেকেন্ড
Audio signal আছে

এখানে অনেক বড় বড় ঢেউ দেখা যাচ্ছে। অর্থাৎ এই সময়ে শক্তিশালী audio signal আছে।

২.৭ থেকে ৯.৬ সেকেন্ড
প্রায় নীরব

এখানে প্রায় সোজা লাইন। অর্থাৎ এই সময়ে audio signal খুব দুর্বল বা প্রায় নেই।

৯.৬ থেকে ১২.৩৩ সেকেন্ড
Audio signal আছে

এখানে আবার বড় বড় ঢেউ দেখা যাচ্ছে।

আমাদের প্রথম পর্যবেক্ষণ: ১২ সেকেন্ডের audio-তে দুটি আলাদা active অংশ আছে, মাঝখানে প্রায় ৭ সেকেন্ড নীরবতা।

এটি গুরুত্বপূর্ণ। কারণ মাঝখানে নীরবতা থাকলে সেটিকে noise ভেবে সরিয়ে ফেলা যাবে না। আগে বুঝতে হবে সেখানে আসলেই নীরবতা আছে কি না।

২. এবার কম্পিউটার দিয়ে পরীক্ষা করি
আমরা তিনটি অংশের শব্দের মাত্রা (RMS) মাপব।

এই command চালাও:
python -c "import soundfile as sf, numpy as np; p='data/processed/cleaned/audio/c20ecfed1300557ae5805f57840113d938b5fd45f69a1a7e7c42203c6d3920d8.wav'; x,sr=sf.read(p); print('0-2.7 sec RMS:',np.sqrt(np.mean(x[:int(2.7*sr)]**2))); print('2.7-9.6 sec RMS:',np.sqrt(np.mean(x[int(2.7*sr):int(9.6*sr)]**2))); print('9.6-12.33 sec RMS:',np.sqrt(np.mean(x[int(9.6*sr):]**2)))"


RMS হলো প্রতিটি অংশের গড় শব্দের শক্তির একটি পরিমাপ।

Audio অংশের তুলনা
০–২.৭ সেকেন্ড
0.2104
২.৭–৯.৬ সেকেন্ড
0.0236
৯.৬–১২.৩৩ সেকেন্ড
0.1856
সহজ ভাষায়:
- প্রথম অংশে শব্দের শক্তি বেশি।
- মাঝের অংশে শব্দের শক্তি অনেক কম।
- শেষ অংশে আবার শব্দের শক্তি বেশি।
মাঝের অংশটি প্রথম অংশের তুলনায় প্রায় ৯ গুণ কম শক্তিশালী।

তবে এটি নীরবতা, দুর্বল signal, নাকি radio static, সেটা এখনো নিশ্চিত নই।

২. এবার Audio-র ছবি (Spectrogram) তৈরি করব
Spectrogram হলো audio-র একটি ছবি। এখানে বোঝা যায় কোন সময়ে কোন frequency-তে শব্দ হচ্ছে।
প্রথম ধাপ
Spectrogram -result 
- X-axis: সময় (Seconds)
- Y-axis: Frequency (Hz)
- হলুদ/কমলা: তুলনামূলক শক্তিশালী audio signal
- কালো/গাঢ়: তুলনামূলক দুর্বল signal
মনে রেখো, হলুদ মানেই speech এবং কালো মানেই noise নয়। Spectrogram দেখে একা noise নিশ্চিত করা যায় না।

প্রথম অংশ: ০ থেকে প্রায় ৩ সেকেন্ড
শক্তিশালী Signal
এখানে হলুদ ও কমলা রং দেখা যাচ্ছে। অর্থাৎ এই সময়ে audio signal শক্তিশালী।

দ্বিতীয় অংশ: প্রায় ৩ থেকে ৯.৫ সেকেন্ড
দুর্বল Signal
এখানে গাঢ় বেগুনি রং। অর্থাৎ signal-এর শক্তি তুলনামূলকভাবে কম।

তৃতীয় অংশ: প্রায় ৯.৫ থেকে ১২.৩ সেকেন্ড
শক্তিশালী Signal
আবার হলুদ ও কমলা রং দেখা যাচ্ছে।

একটি গুরুত্বপূর্ণ কথা: গাঢ় বেগুনি অংশ মানেই noise নয়। এটি নীরবতা বা খুব দুর্বল audio-ও হতে পারে। আবার হলুদ অংশ মানেই মানুষের কথা নয়।

তাই এখনই noise removal করা ঠিক হবে না।

Noise কীভাবে শনাক্ত করতে হয়
Static, distortion এবং background noise পরীক্ষা।

Audio পরিষ্কার করা

FFmpeg এবং noise reduction পরীক্ষা।

Moonshine-এর ভুল বের করা

Reference ও Prediction তুলনা।

Accuracy উন্নত করা

Preprocessing, augmentation এবং fine-tuning।