// chat.h - a conversation with Inkling-2-Mini: writes the prompt like the model's chat template, reuses everything the engine has
// already read, picks the tokens of the answer and splits it into thinking and text.
//
// Prompts are built from token ids.  The special tokens that structure a conversation are placed by this code only: whatever a user
// types or pastes is ordinary text for the model, also "<|message_system|>".
// MIT License - part of the Strata tablet port.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "token_model.h"
#include "tokenizer.h"

namespace ink2::tab {

struct ChatMessage {
    enum class Role { System, User, Assistant };
    Role role = Role::User;
    int64_t id = 0;               // unique over all conversations and growing with time; 0 = not to be remembered
    std::string text;
};

struct ChatOptions {
    double effort = 0.2;          // the model's "Thinking effort level", 0 (no thinking) to 0.99
    int thinking_limit = 0;       // tokens after which the model is told to answer, 0 = none
    int max_new = 0;              // tokens of the answer, 0 = as many as the context can take
    float temperature = 1.0f;     // 0 = always the most likely token
    float top_p = 1.0f;
    float min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;            // 0 = a new one every time
};

struct ChatEvents {               // all optional; called on the thread that runs answer()
    std::function<void(int done, int total)> reading;         // prompt tokens read so far
    std::function<void(std::string_view)> thinking, text;     // complete UTF-8 characters
    std::function<void(int tokens)> token;                    // after every computed token of the answer
};

struct ChatResult {
    enum class End { Finished, Stopped, ContextFull, Limit, Failed };
    End end = End::Failed;
    std::string error;            // for Failed
    std::string text, thinking;
    int prompt_tokens = 0;        // length of the prompt ...
    int reused_tokens = 0;        // ... and how much of it was still known
    int new_tokens = 0, thinking_tokens = 0;
    int dropped_messages = 0;     // old messages that did not fit into the context any more
    double prompt_seconds = 0, answer_seconds = 0;
};

class Chat {
public:
    Chat(TokenModel& model, const Tokenizer& tok) : model_(model), tok_(tok) {}

    // Answers the last message of history.  answer_id: the id the answer will have in the history of the next call.
    // Call arm() before; stop() and answer_now() may be called from any thread after that.
    ChatResult answer(const std::vector<ChatMessage>& history, int64_t answer_id, const ChatOptions& o, const ChatEvents& ev = {});

    void arm() noexcept { model_.clear_stop(); now_.store(false); }
    void stop() noexcept { model_.request_stop(); }
    void answer_now() noexcept { now_.store(true); }          // end the thinking and answer

    // the tokens of the prompt (public for tests); last_turn = where the last message begins
    std::vector<int32_t> prompt(const std::vector<ChatMessage>& history, const ChatOptions& o, size_t& last_turn, int& dropped, std::string& err);

    const std::vector<int32_t>& context() const noexcept { return context_; }

    static std::string effort_text(double effort);            // as the chat template prints it

private:
    struct Answer { std::string text; std::vector<int32_t> tokens; };

    void turn(const ChatMessage& m, bool plain, std::vector<int32_t>& out) const;
    void remember(int64_t id, Answer a);
    int32_t pick(const float* logits, bool ordinary, const int32_t* extra, int n_extra, const ChatOptions& o);

    TokenModel& model_;
    const Tokenizer& tok_;
    std::vector<int32_t> context_;                            // what the model has read
    std::unordered_map<int64_t, Answer> answers_;             // the exact tokens of answers, with their thinking
    std::vector<int64_t> answer_order_;
    int64_t first_kept_ = 0;                                  // the conversation was shortened to start at this message ...
    int64_t plain_until_ = 0;                                 // ... and answers up to this one go without their thinking
    std::mt19937_64 rng_{std::random_device{}()};
    std::atomic<bool> now_{false};
};

}  // namespace ink2::tab
