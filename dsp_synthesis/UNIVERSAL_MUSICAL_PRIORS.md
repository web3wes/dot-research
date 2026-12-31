# Universal 48-Prior Musical Architecture & Zero-Flattening Spec

> **Design Principle — Strictly Additive, Zero-Label, Backward-Compatible Extension:**
> Rather than guessing brittle genre tags or replacing existing capabilities, every transcription, refinement, mixing, and mastering stage uses **4 continuous acoustic detectors** covering **48 musical priors** across 4 layers so no genre's harmonic voicings, ornaments, microtonality, or sub-bass physics are ever flattened.

---

## Layer 1 — Harmonic & Scale/Chord Priors (18 Families)
Replaces the single global 7-note diatonic lockout (`[0, 2, 4, 5, 7, 9, 11]`) with **local `2–4 s` sliding-window scoring** across all 18 harmonic families plus a hard **Acoustic-Evidence Override**:

| # | Family | Pitch-Class Pattern / Behavior | Representative Traditions |
| :-: | :--- | :--- | :--- |
| 1 | Major (Ionian) & Natural Minor (Aeolian) | `[0,2,4,5,7,9,11]`, `[0,2,3,5,7,8,10]` | Pop, Folk, Indie, Ballads |
| 2 | Harmonic Minor | `[0,2,3,5,7,8,11]` (`#7`) | Classical, Neo-Classical Metal, Tango, Flamenco |
| 3 | Melodic / Jazz Minor | `[0,2,3,5,7,9,11]` (`#6, #7`) | Modern Jazz, Fusion, Film Scores, Classical |
| 4 | Dorian | `[0,2,3,5,7,9,10]` (`b3, 6, b7`) | Funk, Neo-Soul, Latin Rock, Celtic, House |
| 5 | Mixolydian | `[0,2,4,5,7,9,10]` (`3, b7`) | Classic Rock, Blues-Rock, Country, Afrobeat |
| 6 | Phrygian | `[0,1,3,5,7,8,10]` (`b2, b3, b6, b7`) | Metal, Dark Trap/Drill, Flamenco, Cinematic |
| 7 | Lydian | `[0,2,4,6,7,9,11]` (`#4`) | Film Scores, Dream-Pop, Prog Rock, Fusion |
| 8 | Locrian | `[0,1,3,5,6,8,10]` (`b2, b5`) | Extreme Metal, Avant-Garde Jazz |
| 9 | Phrygian Dominant / Hijaz / Freygish | `[0,1,4,5,7,8,10]` | Flamenco, Arabic/Turkish/Balkan, Klezmer, Middle-Eastern Trap |
| 10 | Blues Hexatonic & Major/Minor Blues Hybrid | `[0,3,5,6,7,10]` + `[0,2,3,4,5,6,7,9,10]` | Blues, Soul, R&B, Gospel, Rock, Country |
| 11 | 8-Note Bebop Scales (Dominant, Major, Minor) | 8-note chromatic passing-tone masks | Bebop Jazz, Big Band, Neo-Soul runs |
| 12 | Gospel / Neo-Soul / Jazz Extended Voicings | 7/9/11/13ths, `V/ii`–`V/vi`, `bII7` tritone subs, close 2nd clusters | Gospel, R&B, Neo-Soul, Contemporary Jazz |
| 13 | Major & Minor Pentatonic | `[0,2,4,7,9]`, `[0,3,5,7,10]` | Pop, East Asian, West African, Rock leads |
| 14 | Symmetric Scales (Whole-Tone, Diminished/Octatonic `HW`/`WH`, Augmented) | `[0,2,4,6,8,10]`, `[0,1,3,4,6,7,9,10]`, `[0,2,3,5,6,8,9,11]`, `[0,3,4,7,8,11]` | Gospel passing chords, Jazz `7b9`, Impressionist Classical, Film, Shred Metal |
| 15 | Modal Interchange / Borrowed Chords & Mid-Song Key Modulations | Sliding `2–4 s` local windows (never one global key) | `iv` in major, `bVI–bVII–I` rock, Pop/R&B half-step chorus modulations |
| 16 | Power-Chord / Open-5th / Quartal / Quintal Voicings | Protects intentional `+7/+12/+19 st` via onset & decay verification | Rock/Metal `1-5-8`, Jazz quartals `1-4-b7`, Celtic/Ambient drones |
| 17 | Chromatic / Cluster / Atonal Harmonies | Unconstrained 12-tone acoustic mode when local entropy is chromatic | 20th-Century Classical, Horror/Sci-Fi Film, Math-Rock, Experimental |
| 18 | **Universal Acoustic-Evidence Override (Safety Net)** | Any narrowband CQT peak `> -14 dB` backed by onset flux or sustained harmonics bypasses *every* scale prior | Cross-genre hybrids and unheard musical systems |

---

## Layer 2 — Rhythmic, Articulation & Ornamentation Priors (14 Families)
Prevents percussive, ornamental, and expressive timings from being flattened into robotic block chords or erased by duration/median filters:

1. **Rolled / Arpeggiated Chords (`15–95 ms` stagger):** Gospel, R&B/Neo-Soul, Jazz Ballads, Classical Piano/Harp — protected by transient-aware Step 5A.4 gating.
2. **Grace Notes / Acciaccaturas / Gospel Crushed Notes (`15–60 ms`):** Blues, Gospel, Country Honky-Tonk, Celtic Fiddle/Flute — `min_dur_s` drops to `22 ms` when backed by a real onset-flux spike; median-filter bypassed on sharp transient attacks.
3. **Classical & Baroque Ornaments (`30–70 ms`):** Trills, mordents, turns, appoggiaturas — protected from fragment merging and median erasure.
4. **Guitar Strums & Flamenco Rasgueados (`12–65 ms` directional sweeps):** Folk, Pop, Rock, Country, Flamenco, Bossa Nova.
5. **Muted Percussive Comping & Skanks (`20–50 ms`):** Funk chicken-scratch, Disco, Reggae/Ska/Dub off-beat skanks, Afrobeats.
6. **Rapid Virtuoso Runs & Sweep Arpeggios (`35–80 ms` 16th/32nd/sextuplets):** Classical Piano/Strings, Bebop, Metal Shredding, Bluegrass Flatpicking.
7. **Latin Montuno / Tumbao Syncopations & Doubled Octaves:** Salsa, Afro-Cuban, Latin Jazz — onset-verified overtone pruning preserves intentional octave doublings.
8. **Sustain-Pedal (`CC64`) Resonance (`7–12` simultaneous voices):** Ballad Piano, Ambient/Post-Rock, Harp/Vibraphone — adaptive `max_poly = 9–10`.
9. **Slow-Attack Swells & Bowed Legato (`80–400 ms` rise):** Orchestral Strings, Synth Pads, Pedal Steel, Bowed Brass — the *only* regime where split-chord coalescing activates (`ordinary_toro` behavior 100% preserved).
10. **Dry Staccato / Spiccato / Pizzicato (`30–90 ms` decay):** Orchestral Strings, Harpsichord, Synth Arps, Slap Bass.
11. **Tremolo Picking & Rapid Same-Pitch Rolls (`40–90 ms`):** Surf Rock, Metal, Mandolin, Marimba — never stitched into one flat sustained note when inter-hit flux spikes are present.
12. **Drum Flams, Drags, Ghost Snares & Trap Hi-Hat Rolls (`15–45 ms`):** Trap/Drill `32nd/64th` hat triplets, Jazz brushes, Afro-Cuban percussion.
13. **Micro-Timing Swing / Dilla Unquantized Feel / Rubato:** Jazz Swing, Boom-Bap/Neo-Soul, Classical Rubato — zero grid quantization.
14. **Multi-Voice Counterpoint & Call-and-Response:** Fugues, Choir/SATB, Brass Sections, Dual-Lead Guitars — independent onset-verified voice tracking.

---

## Layer 3 — Microtonal & Continuous Pitch-Expression Priors (8 Families)
Prevents expressive pitch inflections and non-440 tuning from being stair-stepped or mis-mapped:

1. **String & Vocal Bends (`+50 to +250 cents`):** Blues, Rock, Soul, R&B — continuous pitch-bend tracking.
2. **Pedal Steel, Slide & Dobro Multi-Voice Glides:** Country, Americana, Hawaiian, Blues.
3. **Trap / Drill / R&B / Amapiano 808 & Log-Drum Portamento Glides:** Rapid octave/5th dives down to `22–35 Hz`.
4. **Non-Western Microtonal Tuning Systems:** Arabic Maqam (`±50 ct`), Indian Raga (`Shrutis`, `Meend`, `Gamak`), Turkish Makam, Indonesian Gamelan (`Slendro`/`Pelog`).
5. **Non-440 Hz Reference Tuning & Tape Varispeed (`432 Hz`, `444 Hz`, `±45 ct`):** Auto-measure global song `A4` cents offset before semitone mapping.
6. **Expressive Vibrato (`4–7 Hz`, `±15–60 ct`):** Vocals, Strings, Sax, Synth Leads, Hammond Leslie — never split notes on vibrato peaks.
7. **Lo-Fi Tape Wow/Flutter & Analog Pitch Envelopes:** Lo-Fi Hip-Hop, Vaporwave, Synthwave, Modular.
8. **Fretless Bass & Upright Intonation:** Jazz, Fusion, R&B Ballads — smooth `f0` slides without semitone glitches.

---

## Layer 4 — Low-End, Sub-Bass & Spectral-Regime Priors (8 Families)
Prevents sub-octave shifting, low-mid mud stacking, and stripped bass articulation:

1. **Ultra-Sub Modern R&B / Trap / Drill / Dubstep / DnB / Cinematic (`18–45 Hz` `F0–F1`):** `22 Hz` pitch floor, `16384`-pt FFT (`2.7 Hz`/bin), pure-sine sub matching, reference-relative `< 30 Hz` master HPF (`20–22 Hz`).
2. **Pipe Organ / Orchestral Contrabass / Taiko (`16–50 Hz`):** Deep acoustic fundamentals + wide `LRA` (`12–18 LU`) preserved cleanly.
3. **Funk / Neo-Soul / Motown / Disco Fingered & Slap Bass (`40–450 Hz`):** Preserve `160–450 Hz` pluck articulation while controlling `100–160 Hz` bloat + kick-keyed `45–130 Hz` dynamic carve.
4. **Rock / Metal Picked & Drop-Tuned Bass (`30.8 Hz` `B0`–`2500 Hz`):** Retain `600–2500 Hz` pick crunch while carving `180–350 Hz` guitar-vs-bass mud.
5. **Acoustic Upright / Jazz Double Bass (`41–350 Hz`):** Preserve woody decay and fingerboard thump without over-gating tails.
6. **EDM / House / Techno Sidechained Rolling Bass (`35–160 Hz`):** Match measured kick-pumping depth/release automatically (never invent when absent, never erase when present).
7. **Reggae / Dub / Dancehall Sub-Heavy Mixes (`30–90 Hz`):** Reference-relative sub-to-mid mastering balance.
8. **Lo-Fi / Vintage Mono / Bandwidth-Limited Mixes:** Respect original mono coherence and natural top/bottom roll-off.

---

## The 4 Zero-Config Continuous Acoustic Detectors (Implementation Blueprint)
1. **Local Sliding-Window Harmonic Engine (`audio_midi_pro.py`):** Scores all 18 scale families per `2.5 s` window + hard Acoustic-Evidence Override (`> -14 dB` CQT peak never suppressed) + global `A4` cents tuning alignment.
2. **Articulation Regime Auto-Classifier (`audio_midi_pro.py`):** Measures onset-flux peakiness, attack rise time, and micro-onset spread (`10–95 ms`) to auto-classify *Percussive/Ornamental* (disables Step 5A.4 rolled-chord flattening, enables `22 ms` grace-note preservation, adaptive `max_poly = 9`, onset-verified overtone pruning) vs. *Swelled/Bowed* (preserves split-chord coalescing on slow pads).
3. **Ultra-Res `22 Hz` Bass & Harmonic-Tilt Engine (`audio_midi_pro.py`, `fx_chains.py`):** `16384`-pt (`2.7 Hz`/bin) bass tracking down to MIDI `17` (`21.8 Hz`), `H1..H5` clean-sub detection (`< 45 Hz`), bounded `30–600 Hz` PSD match-EQ (no blind `520 Hz` articulation chop), and automatic kick-keyed `45–130 Hz` dynamic ducking when kick-bass overlap `> 40%`.
4. **Reference-Adaptive Sub-HPF & Diagnostic Gates #12 & #13 (`auto_master.py`, `mix_audit.py`, `audio_diagnostics_pro.py`):**
   - **Gate #12 (CQT Voicing & Rolled-Chord Stagger Gate):** Verifies `missed_pitch_bins <= 22%`, `wrong_pitch_bins <= 18%`, and rolled-chord onset spread retention on percussive polyphonic stems.
   - **Gate #13 (Per-Section Ultra-Low Sub & Low-Mid Mud Gate):** Checks `15–35`, `35–60`, `60–100`, `100–160`, and `160–350 Hz` dB deltas **per song section** (catching intro sub-booms or groove mud masked by full-song averages) + reference-adaptive `20–22 Hz` master HPF when the reference contains intentional `< 30 Hz` bass.
