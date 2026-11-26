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
}

private func groupAndSortLines(_ fragments: [TextFragment]) -> [String] {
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
        return joined.isEmpty ? nil : joined
    }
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
    guard args.count >= 2 else {
        stderrPrint("Usage: vision_ocr <image_path>")
        return 1
    }

    let imagePath = args[1]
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
            fragments.append(TextFragment(text: str, box: obs.boundingBox))
        }
    }

    let lines = groupAndSortLines(fragments)
    let output = lines.joined(separator: "\n").precomposedStringWithCanonicalMapping
    if !output.isEmpty, let data = (output + "\n").data(using: .utf8) {
        FileHandle.standardOutput.write(data)
    }
    return 0
}

exit(run())
