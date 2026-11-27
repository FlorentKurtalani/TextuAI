import Foundation
import CoreGraphics
import ImageIO
import Vision

private func stderrPrint(_ message: String) {
    if let data = (message + "\n").data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
}

private struct TextFragment {
    let text: String
    let box: CGRect
    let confidence: Float
}

private struct GroupedLine {
    let text: String
    let x0: Double
    let y0: Double
    let x1: Double
    let y1: Double
    let confidence: Double
}

private func groupAndSortLinesDetailed(_ fragments: [TextFragment]) -> [GroupedLine] {
    guard !fragments.isEmpty else { return [] }

    // Vision normalized coordinates have origin at bottom-left (higher midY = higher on page).
    let sortedByY = fragments.sorted { a, b in
        if abs(a.box.midY - b.box.midY) > 0.0001 {
            return a.box.midY > b.box.midY
        }
        return a.box.minX < b.box.minX
    }

    var lines: [[TextFragment]] = []
    for frag in sortedByY {
        if var lastLine = lines.last {
            let avgMidY = lastLine.map(\.box.midY).reduce(0, +) / CGFloat(lastLine.count)
            let avgHeight = lastLine.map(\.box.height).reduce(0, +) / CGFloat(lastLine.count)
            let tolerance = max(avgHeight, frag.box.height) * 0.55

            if abs(frag.box.midY - avgMidY) <= tolerance {
                lastLine.append(frag)
                lines[lines.count - 1] = lastLine
                continue
            }
        }
        lines.append([frag])
    }

    return lines.compactMap { line in
        let ordered = line.sorted { $0.box.minX < $1.box.minX }
        let joined = ordered
            .map { $0.text.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .joined(separator: " ")
            .precomposedStringWithCanonicalMapping
        guard !joined.isEmpty else { return nil }
        let minX = ordered.map(\.box.minX).min() ?? 0
        let maxX = ordered.map(\.box.maxX).max() ?? 1
        let minY = ordered.map(\.box.minY).min() ?? 0
        let maxY = ordered.map(\.box.maxY).max() ?? 1
        let avgConf = ordered.map { Double($0.confidence) }.reduce(0, +) / Double(ordered.count)
        // Convert Vision bottom-left origin to top-left [0..1] coordinates.
        return GroupedLine(
            text: joined,
            x0: Double(minX),
            y0: Double(max(0, 1.0 - maxY)),
            x1: Double(maxX),
            y1: Double(min(1.0, 1.0 - minY)),
            confidence: avgConf
        )
    }
}

private func groupAndSortLines(_ fragments: [TextFragment]) -> [String] {
    return groupAndSortLinesDetailed(fragments).map(\.text)
}

private func extractOrientation(from source: CGImageSource) -> CGImagePropertyOrientation {
    guard
        let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
        let raw = props[kCGImagePropertyOrientation] as? UInt32,
        let orientation = CGImagePropertyOrientation(rawValue: raw)
    else {
        return .up
    }
    return orientation
}

private func run() -> Int32 {
    let args = CommandLine.arguments
    let jsonMode = args.contains("--json")
    let positional = args.dropFirst().filter { $0 != "--json" }
    guard let imagePath = positional.first else {
        stderrPrint("Usage: vision_ocr [--json] <image_path>")
        return 1
    }

    let imageURL = URL(fileURLWithPath: imagePath)
    guard FileManager.default.fileExists(atPath: imageURL.path) else {
        stderrPrint("vision_ocr: file not found: \(imagePath)")
        return 2
    }

    guard let source = CGImageSourceCreateWithURL(imageURL as CFURL, nil),
          let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil)
    else {
        stderrPrint("vision_ocr: failed to decode image: \(imagePath)")
        return 2
    }

    let orientation = extractOrientation(from: source)
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    if #available(macOS 13.0, *) {
        request.automaticallyDetectsLanguage = true
    }

    let handler = VNImageRequestHandler(cgImage: cgImage, orientation: orientation, options: [:])
    do {
        try handler.perform([request])
    } catch {
        stderrPrint("vision_ocr: Vision request failed: \(error.localizedDescription)")
        return 3
    }

    let observations = request.results ?? []
    var fragments: [TextFragment] = []
    fragments.reserveCapacity(observations.count)

    for obs in observations {
        guard let candidate = obs.topCandidates(1).first else { continue }
        let str = candidate.string.trimmingCharacters(in: .whitespacesAndNewlines)
        if !str.isEmpty {
            fragments.append(TextFragment(text: str, box: obs.boundingBox, confidence: candidate.confidence))
        }
    }

    if jsonMode {
        let grouped = groupAndSortLinesDetailed(fragments)
        let payload: [[String: Any]] = grouped.map { item in
            [
                "text": item.text,
                "bbox": [item.x0, item.y0, item.x1, item.y1],
                "confidence": item.confidence
            ]
        }
        if let jsonData = try? JSONSerialization.data(withJSONObject: payload, options: []) {
            FileHandle.standardOutput.write(jsonData)
            FileHandle.standardOutput.write(Data("\n".utf8))
        }
        return 0
    }

    let lines = groupAndSortLines(fragments)
    let output = lines.joined(separator: "\n").precomposedStringWithCanonicalMapping
    if !output.isEmpty, let data = (output + "\n").data(using: .utf8) {
        FileHandle.standardOutput.write(data)
    }
    return 0
}

exit(run())
