# Strata Tablet

An Android app that runs the language model **Inkling-2-Mini** (26.4 billion parameters, 3.4 billion of them active per token)
on the tablet itself. It is a port of the CPU engine of [Strata](https://github.com/Niko1221/Strata): the model file is larger than
the memory an app can count on, so the parts that are needed often stay in RAM and the rest is read from storage while the model writes.

Made for a Galaxy Tab S12 Ultra with 16 GB RAM. After the model has been downloaded, the app works offline.

## What you need

- Android 12 or later on a 64-bit ARM chip. The fast code needs the dot-product instructions, which tablet chips have had since
  about 2018; without them the app works, but far too slowly.
- 12 GB RAM or more is recommended. With less the app still works, but reads much more from storage and answers slowly.
- 12 GB of free storage. The model is a separate download of 10.5 GB from
  [strata-engine/Inkling-2-Mini-Strata](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata), which the app does by itself. If you have
  the file `Inkling-2-Mini-SQ-10.strata` already, the app can also copy it from the tablet's storage.

Limits: text only (the original model also reads images), and only this one model.

## Memory

The model has two parts: about 1 GB that every token needs and that stays in RAM, and 3,072 experts (8 GB) of which every token uses some.

- The app keeps as many experts in RAM as Android can spare, leaves at least 1 GB of the available memory alone, and loads the most
  used ones ahead of time. If Android takes memory back, the app notices and settles for less.
- The model is never written to swap. It is mapped from its file, so Android can drop a part of it at any time and read it again.
- **Memory Boost / RAM Plus** does not make the model faster by itself, because virtual memory is storage, and reading the model
  from its own file is faster than from there. It still helps: Android can move other apps out of RAM. If it is on, the app claims
  up to 2 GB more for the model.
- A chat takes 0.4 GB for 8,000 tokens and 1.2 GB for 32,000. The length can be changed in the settings.

## Building

You need JDK 17 or later and the Android SDK with these packages:

```bash
sdkmanager "platforms;android-37.2" "build-tools;36.1.0" "ndk;29.0.14206865" "cmake;3.31.6"
```

```bash
./gradlew :app:assembleRelease
```

The release build is signed if there is a file `keystore.properties` in this folder with `storeFile` (a path from this folder),
`storePassword`, `keyAlias` and `keyPassword`. Never commit it. Android installs an update only if it is signed with the same key as the installed app.

`-Pstrata.abi=x86_64` builds the app for an emulator.

## Tests

The app, without the model (a stand-in answers):

```bash
./gradlew :app:testDebugUnitTest
```

The engine, on a computer with an x86 processor with AVX-512 or an ARM processor:

```bash
cmake -S engine -B build/engine -G Ninja && ninja -C build/engine
```

```bash
build/engine/kernels_test && build/engine/pool_test
```

With the model there is more to try:

```bash
build/engine/strata-tablet Inkling-2-Mini-SQ-10.strata selftest
```

```bash
build/engine/strata-tablet Inkling-2-Mini-SQ-10.strata chat engine/data/inkling2.vocab "What is the capital of France?"
```

The whole app with the real model, on the same computer:

```bash
cmake -S engine -B build/jni -G Ninja -DSTRATA_TABLET_JNI=ON -DSTRATA_TABLET_TOOLS=OFF && ninja -C build/jni
```

```bash
./gradlew :app:testDebugUnitTest --tests '*RealModelTest' -Pstrata.model=/path/to/Inkling-2-Mini-SQ-10.strata -Pstrata.lib=$PWD/build/jni
```

`tokenizer_test` and `chat_test` compare with the original tokenizer and chat template; `engine/tools/make_*_vectors.py` write their input.

## How it is made

| Folder | What it does |
| --- | --- |
| `engine/src/tablet/model.*` | The model, following Strata's `ink_cpu_backend.cpp` and `inkling2_loop.cpp` |
| `engine/src/tablet/expert_cache.*` | Which experts are in RAM, reading ahead, reacting to Android |
| `engine/src/tablet/kernels*` | The arithmetic for ARM and x86; both give exactly the same numbers |
| `engine/src/tablet/tokenizer.*`, `chat.*` | Text to tokens, the chat format, reuse of what has already been read |
| `engine/src/tablet/session.*` | All of it together, and the search for the best number of threads |
| `engine/src/android/jni.cpp` | The bridge to Kotlin |
| `app/.../engine` | The process that holds the model, apart from the user interface |
| `app/.../work` | Download with resume and checksum, import, notification for work in the background |
| `app/.../ui` | The user interface |

Files taken over from Strata: `engine/include/strata`, `engine/src/artifact`, `engine/src/quant` and, shortened, `engine/src/inkling2`.
The kernels are written new for ARM and compared bit by bit with Strata's reference code in `kernels_test`. One difference is on
purpose: Strata's CPU backend rounds some values of the context memory wrongly (`f32_to_fp16` in `ink_batch.h` loses a carry), this port
rounds them correctly.

## Licences

This port and Strata: MIT, see [LICENSE](LICENSE). The model Inkling-2-Mini is by Thinking Machines Lab, Apache License 2.0; it is not part of this
folder. The Zstandard decoder in `engine/third_party` is under the BSD licence. The app shows all licences under Settings.
