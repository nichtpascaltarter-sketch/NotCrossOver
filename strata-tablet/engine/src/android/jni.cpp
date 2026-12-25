// jni.cpp - the bridge between the app's engine process (Native.kt) and the C++ engine.
//
// Text crosses the border as UTF-8 byte arrays: JNI strings use another encoding for emoji and would break them.
// MIT License - part of the Strata tablet port.
#include <jni.h>

#include <algorithm>
#include <string>
#include <vector>

#include "kernels.h"
#include "session.h"

using namespace ink2::tab;

namespace {

jclass g_error;                      // java/io/IOException

void fail(JNIEnv* env, const std::string& message) { env->ThrowNew(g_error, message.empty() ? "unknown error" : message.c_str()); }

std::string bytes_of(JNIEnv* env, jbyteArray a) {
    std::string s;
    if (!a) return s;
    s.resize(static_cast<size_t>(env->GetArrayLength(a)));
    env->GetByteArrayRegion(a, 0, static_cast<jsize>(s.size()), reinterpret_cast<jbyte*>(s.data()));
    return s;
}

std::string string_of(JNIEnv* env, jstring j) {
    if (!j) return {};
    const char* p = env->GetStringUTFChars(j, nullptr);
    std::string s = p ? p : "";
    if (p) env->ReleaseStringUTFChars(j, p);
    return s;
}

Session& at(jlong h) { return *reinterpret_cast<Session*>(h); }

// long Native.open(String path, byte[] vocab, int maxContext, int threads, int tunedThreads, long cacheBytes, OpenListener l)
jlong native_open(JNIEnv* env, jclass, jstring path, jbyteArray vocab, jint context, jint threads, jint tuned, jlong cache, jobject listener) {
    SessionOptions o;
    o.engine.path = string_of(env, path);
    o.engine.max_context = context;
    o.engine.cache_bytes = cache;
    o.threads = threads;
    o.tuned_threads = tuned;
    const std::string v = bytes_of(env, vocab);
    jmethodID progress = nullptr;
    if (listener) progress = env->GetMethodID(env->GetObjectClass(listener), "progress", "(F)V");
    std::string err;
    auto s = Session::open(o, reinterpret_cast<const uint8_t*>(v.data()), v.size(), err, [&](double p) {
        if (!progress || env->ExceptionCheck()) return;
        env->CallVoidMethod(listener, progress, static_cast<jfloat>(p));
    });
    if (env->ExceptionCheck()) return 0;
    if (!s) { fail(env, err); return 0; }
    return reinterpret_cast<jlong>(s.release());
}

void native_close(JNIEnv*, jclass, jlong h) { delete reinterpret_cast<Session*>(h); }
void native_arm(JNIEnv*, jclass, jlong h) { at(h).arm(); }
void native_stop(JNIEnv*, jclass, jlong h) { at(h).stop(); }
void native_answer_now(JNIEnv*, jclass, jlong h) { at(h).answer_now(); }
void native_configure(JNIEnv*, jclass, jlong h, jint threads, jlong cache) {
    at(h).set_threads(threads);
    at(h).set_cache(cache);
}
void native_visible(JNIEnv*, jclass, jlong h, jboolean on) { at(h).set_visible(on); }

// double[] Native.answer(long h, int[] roles, long[] ids, byte[][] texts, long answerId, double[] options, AnswerListener l)
//   options: effort, thinkingLimit, maxNew, temperature, topP, minP, topK
//   result:  end, promptTokens, reusedTokens, newTokens, thinkingTokens, droppedMessages, promptSeconds, answerSeconds
jdoubleArray native_answer(JNIEnv* env, jclass, jlong h, jintArray roles, jlongArray ids, jobjectArray texts, jlong answer_id, jdoubleArray options, jobject listener) {
    const jsize n = env->GetArrayLength(roles);
    std::vector<jint> role(static_cast<size_t>(n));
    std::vector<jlong> id(static_cast<size_t>(n));
    env->GetIntArrayRegion(roles, 0, n, role.data());
    env->GetLongArrayRegion(ids, 0, n, id.data());
    std::vector<ChatMessage> history(static_cast<size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        auto t = static_cast<jbyteArray>(env->GetObjectArrayElement(texts, i));
        history[static_cast<size_t>(i)] = {static_cast<ChatMessage::Role>(std::clamp<int>(role[static_cast<size_t>(i)], 0, 2)), id[static_cast<size_t>(i)], bytes_of(env, t)};
        env->DeleteLocalRef(t);
    }
    jdouble op[7] = {0.2, 0, 0, 1, 1, 0, 64};
    env->GetDoubleArrayRegion(options, 0, std::min<jsize>(7, env->GetArrayLength(options)), op);
    if (env->ExceptionCheck()) return nullptr;
    ChatOptions o;
    o.effort = op[0];
    o.thinking_limit = static_cast<int>(op[1]);
    o.max_new = static_cast<int>(op[2]);
    o.temperature = static_cast<float>(op[3]);
    o.top_p = static_cast<float>(op[4]);
    o.min_p = static_cast<float>(op[5]);
    o.top_k = static_cast<int>(op[6]);

    jclass c = env->GetObjectClass(listener);
    jmethodID reading = env->GetMethodID(c, "reading", "(II)V"), text = env->GetMethodID(c, "text", "(Z[B)V");
    if (!reading || !text) return nullptr;
    Session& s = at(h);
    // an exception in the app's code ends the answer
    auto checked = [&] { if (env->ExceptionCheck()) s.stop(); };
    auto send = [&](std::string_view t, bool thinking) {
        if (env->ExceptionCheck()) return;
        jbyteArray a = env->NewByteArray(static_cast<jsize>(t.size()));
        if (a) {
            env->SetByteArrayRegion(a, 0, static_cast<jsize>(t.size()), reinterpret_cast<const jbyte*>(t.data()));
            env->CallVoidMethod(listener, text, static_cast<jboolean>(thinking), a);
            env->DeleteLocalRef(a);
        }
        checked();
    };
    ChatEvents ev;
    ev.reading = [&](int done, int total) {
        if (env->ExceptionCheck()) return;
        env->CallVoidMethod(listener, reading, done, total);
        checked();
    };
    ev.thinking = [&](std::string_view t) { send(t, true); };
    ev.text = [&](std::string_view t) { send(t, false); };
    const ChatResult r = s.answer(history, answer_id, o, ev);
    if (env->ExceptionCheck()) return nullptr;
    if (r.end == ChatResult::End::Failed) { fail(env, r.error); return nullptr; }
    const jdouble out[8] = {static_cast<double>(static_cast<int>(r.end)), static_cast<double>(r.prompt_tokens), static_cast<double>(r.reused_tokens), static_cast<double>(r.new_tokens),
                            static_cast<double>(r.thinking_tokens), static_cast<double>(r.dropped_messages), r.prompt_seconds, r.answer_seconds};
    jdoubleArray a = env->NewDoubleArray(8);
    if (a) env->SetDoubleArrayRegion(a, 0, 8, out);
    return a;
}

// long[] Native.stats(long h); the order is that of EngineStats.kt
jlongArray native_stats(JNIEnv* env, jclass, jlong h) {
    const SessionStats s = at(h).stats();
    const jlong out[] = {s.cache.resident, s.cache.total, s.cache.resident_bytes, s.cache.total_bytes, s.cache.budget_bytes, static_cast<jlong>(s.cache.hits), static_cast<jlong>(s.cache.misses),
                         static_cast<jlong>(s.cache.read_bytes), static_cast<jlong>(s.cache.stall_seconds * 1000), static_cast<jlong>(s.cache.kernel_evictions), s.threads, s.tuned_threads, s.context, s.max_context,
                         s.hot_bytes, s.memory.total, s.memory.available, s.memory.swap_total, s.memory.swap_free};
    constexpr jsize n = sizeof out / sizeof out[0];
    jlongArray a = env->NewLongArray(n);
    if (a) env->SetLongArrayRegion(a, 0, n, out);
    return a;
}

jstring native_kernels(JNIEnv* env, jclass) { return env->NewStringUTF(int_kernels().name); }

}  // namespace

extern "C" JNIEXPORT jint JNI_OnLoad(JavaVM* vm, void*) {
    JNIEnv* env = nullptr;
    if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK) return JNI_ERR;
    jclass e = env->FindClass("java/io/IOException");
    if (!e) return JNI_ERR;
    g_error = static_cast<jclass>(env->NewGlobalRef(e));
    jclass c = env->FindClass("local/strata/tablet/engine/Native");
    if (!c) return JNI_ERR;
#define L "local/strata/tablet/engine/"
    const JNINativeMethod m[] = {
        {const_cast<char*>("open"), const_cast<char*>("(Ljava/lang/String;[BIIIJL" L "OpenListener;)J"), reinterpret_cast<void*>(native_open)},
        {const_cast<char*>("close"), const_cast<char*>("(J)V"), reinterpret_cast<void*>(native_close)},
        {const_cast<char*>("arm"), const_cast<char*>("(J)V"), reinterpret_cast<void*>(native_arm)},
        {const_cast<char*>("stop"), const_cast<char*>("(J)V"), reinterpret_cast<void*>(native_stop)},
        {const_cast<char*>("answerNow"), const_cast<char*>("(J)V"), reinterpret_cast<void*>(native_answer_now)},
        {const_cast<char*>("configure"), const_cast<char*>("(JIJ)V"), reinterpret_cast<void*>(native_configure)},
        {const_cast<char*>("visible"), const_cast<char*>("(JZ)V"), reinterpret_cast<void*>(native_visible)},
        {const_cast<char*>("answer"), const_cast<char*>("(J[I[J[[BJ[DL" L "AnswerListener;)[D"), reinterpret_cast<void*>(native_answer)},
        {const_cast<char*>("stats"), const_cast<char*>("(J)[J"), reinterpret_cast<void*>(native_stats)},
        {const_cast<char*>("kernels"), const_cast<char*>("()Ljava/lang/String;"), reinterpret_cast<void*>(native_kernels)},
    };
    if (env->RegisterNatives(c, m, sizeof m / sizeof m[0]) != JNI_OK) return JNI_ERR;
    return JNI_VERSION_1_6;
}
