// appletranslate: Apple's on-device Translation framework from the command line.
// stdin: one JSON per line {"texts": [...], "from": "de", "to": "en"}
// stdout: {"texts": [...]} or {"error": "..."}
// `appletranslate --check de en` prints the language pair's status.

import Foundation
import Translation

func emit(_ obj: Any) {
    let data = try! JSONSerialization.data(withJSONObject: obj)
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write("\n".data(using: .utf8)!)
}

struct Req: Decodable { let texts: [String]; let from: String; let to: String }

@main
struct AppleTranslate {
    static func main() async {
        let args = CommandLine.arguments
        if args.count >= 4 && args[1] == "--check" {
            let status = await LanguageAvailability().status(from: Locale.Language(identifier: args[2]),
                                                             to: Locale.Language(identifier: args[3]))
            print("status \(args[2])→\(args[3]): \(status)")
            return
        }
        var sessions: [String: TranslationSession] = [:]
        while let line = readLine(strippingNewline: true) {
            guard let req = try? JSONDecoder().decode(Req.self, from: Data(line.utf8)) else {
                emit(["error": "bad request"]); continue
            }
            let key = "\(req.from)-\(req.to)"
            let session = sessions[key] ?? TranslationSession(installedSource: Locale.Language(identifier: req.from),
                                                               target: Locale.Language(identifier: req.to))
            sessions[key] = session
            do {
                let responses = try await session.translations(from: req.texts.map { TranslationSession.Request(sourceText: $0) })
                emit(["texts": responses.map { $0.targetText }])
            } catch {
                emit(["error": String(describing: error)])
            }
        }
    }
}
