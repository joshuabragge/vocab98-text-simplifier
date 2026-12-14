// applefm: a line-oriented bridge to Apple's on-device language model
// (FoundationModels, macOS 26) for the simplify lab.
//
// stdin, one JSON object per line:
//   {"instructions": "...", "prompt": "...",
//    "mode": "text" | "rewrite" | "bool" | "alternatives" | "choice",  (default "text")
//    "choices": ["…", …],                     (choice mode: the answer must be one of these)
//    "samples": N, "temperature": t}          (optional: N sampled answers)
// stdout, one JSON object per line:
//   text:    {"texts": ["..."]}
//   rewrite: {"rewrites": [{"sentence": "...", "replacements": [{"original": "...", "simple": "..."}]}]}
//   bool:    {"answers": [true, ...]}
//   alternatives: {"alternatives": [["...", ...], ...]}  (one list per sample)
//   choice:  {"choices": ["…", …]}  (one per sample; constrained decoding, never outside the list)
//   or {"error": "..."}
// `applefm --check` prints availability and supported languages.
//
// A fresh session per answer. samples == 1 (default) uses greedy decoding,
// so the same input gives the same output; samples > 1 draws with seeds
// 1…N at the given temperature (reproducible too).

import Foundation
import FoundationModels

struct Request: Decodable {
    let instructions: String
    let prompt: String
    let mode: String?
    let samples: Int?
    let temperature: Double?
    let choices: [String]?
}

@Generable
struct Replacement: Encodable {
    @Guide(description: "The difficult word or phrase as it appears in the original sentence")
    let original: String
    @Guide(description: "The simple German word or short phrase used instead")
    let simple: String
}

// Properties are generated in declaration order: the replacements come
// first, so the model plans the swaps and then writes the sentence that
// uses them (§27 item 2), instead of writing first and describing after.
@Generable
struct Rewrite: Encodable {
    @Guide(description: "First: every replacement, one per difficult word")
    let replacements: [Replacement]
    @Guide(description: "Then: the sentence in simple, correct German, using exactly these replacements")
    let sentence: String
}

@Generable
struct Alternatives: Encodable {
    @Guide(description: "Up to three very common German words that mean the same as the given word in this sentence. Each is ONE word in its dictionary base form: infinitive for verbs, nominative singular for nouns, base form for adjectives. Same word type as the given word.", .maximumCount(3))
    let words: [String]
}

func emit(_ obj: Any) {
    let data = try! JSONSerialization.data(withJSONObject: obj)
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write("\n".data(using: .utf8)!)
}

func options(_ i: Int, _ req: Request) -> GenerationOptions {
    if (req.samples ?? 1) <= 1 { return GenerationOptions(sampling: .greedy) }
    return GenerationOptions(sampling: .random(top: 40, seed: UInt64(i + 1)),
                             temperature: req.temperature ?? 0.8)
}

@main
struct AppleFM {
    static func main() async {
        let model = SystemLanguageModel.default
        if CommandLine.arguments.contains("--check") {
            print("availability: \(model.availability)")
            print("languages: \(model.supportedLanguages.map { $0.languageCode?.identifier ?? "?" }.sorted())")
            return
        }
        while let line = readLine(strippingNewline: true) {
            guard let req = try? JSONDecoder().decode(Request.self, from: Data(line.utf8)) else {
                emit(["error": "bad request"]); continue
            }
            let n = max(1, req.samples ?? 1)
            do {
                switch req.mode ?? "text" {
                case "rewrite":
                    var out: [[String: Any]] = []
                    for i in 0..<n {
                        let s = LanguageModelSession(model: model, instructions: req.instructions)
                        let r = try await s.respond(to: req.prompt, generating: Rewrite.self, options: options(i, req))
                        let data = try JSONEncoder().encode(r.content)
                        out.append(try JSONSerialization.jsonObject(with: data) as! [String: Any])
                    }
                    emit(["rewrites": out])
                case "alternatives":
                    var out: [[String]] = []
                    for i in 0..<n {
                        let s = LanguageModelSession(model: model, instructions: req.instructions)
                        out.append(try await s.respond(to: req.prompt, generating: Alternatives.self, options: options(i, req)).content.words)
                    }
                    emit(["alternatives": out])
                case "choice":
                    // Guided generation over a dynamic schema: the model can only
                    // produce one of the given strings (selection, not composition).
                    let root = DynamicGenerationSchema(name: "Choice", anyOf: req.choices ?? [])
                    let schema = try GenerationSchema(root: root, dependencies: [])
                    var out: [String] = []
                    for i in 0..<n {
                        let s = LanguageModelSession(model: model, instructions: req.instructions)
                        let r = try await s.respond(to: req.prompt, schema: schema, options: options(i, req))
                        out.append(try r.content.value(String.self))
                    }
                    emit(["choices": out])
                case "bool":
                    var out: [Bool] = []
                    for i in 0..<n {
                        let s = LanguageModelSession(model: model, instructions: req.instructions)
                        out.append(try await s.respond(to: req.prompt, generating: Bool.self, options: options(i, req)).content)
                    }
                    emit(["answers": out])
                default:
                    var out: [String] = []
                    for i in 0..<n {
                        let s = LanguageModelSession(model: model, instructions: req.instructions)
                        out.append(try await s.respond(to: req.prompt, options: options(i, req)).content)
                    }
                    emit(["texts": out])
                }
            } catch {
                emit(["error": String(describing: error)])
            }
        }
    }
}
