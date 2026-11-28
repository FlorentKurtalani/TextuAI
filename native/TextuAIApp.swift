import Cocoa
import Darwin
import WebKit

@MainActor
final class TextuAIAppDelegate: NSObject, NSApplicationDelegate, WKUIDelegate, WKNavigationDelegate, WKDownloadDelegate, WKScriptMessageHandler {
    private var window: NSWindow!
    private var webView: WKWebView!
    private var splashView: NSView!
    private var splashStatusLabel: NSTextField!

    private var backendProcess: Process?
    private var logFileHandle: FileHandle?
    private var serverPort: UInt16 = 0
    private var healthPollTask: Task<Void, Never>?
    private var hasRevealedWebView = false
    private var activeDownloads: Set<WKDownload> = []

    private let obsidianColor = NSColor(red: 0.043, green: 0.043, blue: 0.051, alpha: 1.0)
    private let alabasterColor = NSColor(red: 0.961, green: 0.961, blue: 0.969, alpha: 1.0)
    private let secondaryTextColor = NSColor(red: 0.557, green: 0.557, blue: 0.576, alpha: 1.0)

    // MARK: - Application Lifecycle

    func applicationDidFinishLaunching(_ notification: Notification) {
        setupMainMenu()
        setupWindow()
        NSApp.activate(ignoringOtherApps: true)

        let workspacePath = resolveWorkspacePath()
        serverPort = findFreePort()

        do {
            try launchBackend(workspacePath: workspacePath, port: serverPort)
            startHealthPolling(port: serverPort)
        } catch {
            showStartupError("Failed to start local engine: \(error.localizedDescription)")
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        healthPollTask?.cancel()
        healthPollTask = nil
        terminateBackend()
    }

    // MARK: - Workspace & Networking Helpers

    private func resolveWorkspacePath() -> String {
        // Prefer self-contained portable runtime inside TextuAI.app/Contents/Resources/runtime
        // (zero Desktop TCC prompts, zero external user-home Python dependencies).
        if let resourceURL = Bundle.main.resourceURL {
            let bundledRuntime = resourceURL.appendingPathComponent("runtime", isDirectory: true)
            let portablePython = bundledRuntime.appendingPathComponent("python/bin/python3.12").path
            let venvPython = bundledRuntime.appendingPathComponent(".venv/bin/python").path
            if FileManager.default.isExecutableFile(atPath: portablePython)
                || FileManager.default.isExecutableFile(atPath: venvPython)
            {
                return bundledRuntime.path
            }
        }

        if let configured = Bundle.main.object(forInfoDictionaryKey: "TextuAIWorkspacePath") as? String {
            let trimmed = configured.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty, FileManager.default.fileExists(atPath: trimmed) {
                return trimmed
            }
        }

        // Fallback when executed directly from <repo>/native/bin/TextuAI
        let execURL = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
        let repoCandidate = execURL
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        if FileManager.default.fileExists(atPath: repoCandidate.appendingPathComponent(".venv/bin/python").path) {
            return repoCandidate.path
        }

        // Final dynamic home fallback (never hardcode username)
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Desktop/TextuAI")
            .path
    }

    private func findFreePort() -> UInt16 {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return 8765 }
        defer { close(fd) }

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))

        let bindStatus = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                Darwin.bind(fd, sockPtr, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindStatus == 0 else { return 8765 }

        var boundAddr = sockaddr_in()
        var addrLen = socklen_t(MemoryLayout<sockaddr_in>.size)
        let nameStatus = withUnsafeMutablePointer(to: &boundAddr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                getsockname(fd, sockPtr, &addrLen)
            }
        }
        guard nameStatus == 0 else { return 8765 }
        return UInt16(bigEndian: boundAddr.sin_port)
    }

    // MARK: - Backend Process Management

    private func launchBackend(workspacePath: String, port: UInt16) throws {
        let workspaceURL = URL(fileURLWithPath: workspacePath, isDirectory: true)
        let portablePythonHome = workspaceURL.appendingPathComponent("python", isDirectory: true)
        let portablePythonBin = portablePythonHome.appendingPathComponent("bin/python3.12").path
        let venvPythonBin = workspaceURL.appendingPathComponent(".venv/bin/python").path
        let sitePackages = workspaceURL.appendingPathComponent(".venv/lib/python3.12/site-packages").path

        let usePortablePython = FileManager.default.isExecutableFile(atPath: portablePythonBin)
        let pythonPath = usePortablePython ? portablePythonBin : venvPythonBin

        guard FileManager.default.isExecutableFile(atPath: pythonPath) else {
            throw NSError(
                domain: "com.textuai.app",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Python runtime not found at \(pythonPath)"]
            )
        }

        let homeURL = ProcessInfo.processInfo.environment["HOME"]
            .flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0, isDirectory: true) }
            ?? FileManager.default.homeDirectoryForCurrentUser
        let logDir = homeURL
            .appendingPathComponent("Library/Logs/TextuAI", isDirectory: true)
        try FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)

        let logURL = logDir.appendingPathComponent("backend.log")
        if !FileManager.default.fileExists(atPath: logURL.path) {
            FileManager.default.createFile(atPath: logURL.path, contents: nil)
        }

        let handle = try FileHandle(forWritingTo: logURL)
        try handle.seekToEnd()
        let banner = "\n--- TextuAI launch [\(ISO8601DateFormatter().string(from: Date()))] port=\(port) ---\n"
        if let data = banner.data(using: .utf8) {
            try handle.write(contentsOf: data)
        }
        self.logFileHandle = handle

        var env = ProcessInfo.processInfo.environment
        let standardPaths = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        let venvBin = workspaceURL.appendingPathComponent(".venv/bin").path
        let portableBin = portablePythonHome.appendingPathComponent("bin").path
        let existingPath = env["PATH"] ?? ""
        if usePortablePython {
            env["PYTHONHOME"] = portablePythonHome.path
            env["PYTHONPATH"] = "\(workspacePath):\(sitePackages)"
            env["PYTHONNOUSERSITE"] = "1"
            env["PATH"] = "\(venvBin):\(portableBin):\(standardPaths)"
        } else {
            env["PATH"] = existingPath.isEmpty ? standardPaths : "\(existingPath):\(standardPaths)"
        }
        env["PYTHONUNBUFFERED"] = "1"
        env["TEXTUAI_NATIVE"] = "1"

        if let resourcePath = Bundle.main.resourcePath {
            let bundledVision = URL(fileURLWithPath: resourcePath)
                .appendingPathComponent("vision_ocr")
                .path
            if FileManager.default.isExecutableFile(atPath: bundledVision) {
                env["TEXTUAI_VISION_BIN"] = bundledVision
            } else {
                env["TEXTUAI_VISION_BIN"] = URL(fileURLWithPath: workspacePath)
                    .appendingPathComponent("native/bin/vision_ocr")
                    .path
            }
        } else {
            env["TEXTUAI_VISION_BIN"] = URL(fileURLWithPath: workspacePath)
                .appendingPathComponent("native/bin/vision_ocr")
                .path
        }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: pythonPath)
        process.currentDirectoryURL = URL(fileURLWithPath: workspacePath)
        process.arguments = [
            "-m", "uvicorn",
            "backend.api.main:app",
            "--host", "127.0.0.1",
            "--port", "\(port)",
            "--log-level", "warning",
        ]
        process.environment = env
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = handle
        process.standardError = handle

        try process.run()
        self.backendProcess = process
    }

    private func terminateBackend() {
        guard let process = backendProcess else { return }
        backendProcess = nil

        if process.isRunning {
            let pid = process.processIdentifier
            process.terminate()

            let deadline = Date().addingTimeInterval(1.0)
            while process.isRunning && Date() < deadline {
                usleep(25_000)
            }
            if process.isRunning && pid > 0 {
                kill(pid, SIGKILL)
                usleep(50_000)
            }
        }

        if let handle = logFileHandle {
            try? handle.close()
            logFileHandle = nil
        }
    }

    private func startHealthPolling(port: UInt16) {
        guard let healthURL = URL(string: "http://127.0.0.1:\(port)/api/health"),
              let appURL = URL(string: "http://127.0.0.1:\(port)/?native=1") else {
            showStartupError("Invalid local server address.")
            return
        }

        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 0.5
        config.timeoutIntervalForResource = 0.5
        config.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        let session = URLSession(configuration: config)

        healthPollTask = Task { [weak self] in
            defer { session.invalidateAndCancel() }
            let deadline = Date().addingTimeInterval(15.0)

            while !Task.isCancelled && Date() < deadline {
                if let process = self?.backendProcess, !process.isRunning {
                    self?.showStartupError("Local engine exited early. Check ~/Library/Logs/TextuAI/backend.log")
                    return
                }

                do {
                    let (_, response) = try await session.data(from: healthURL)
                    if let http = response as? HTTPURLResponse, http.statusCode == 200 {
                        self?.loadStudioUI(url: appURL)
                        return
                    }
                } catch {
                    // Backend is still starting up; retry in 60ms.
                }

                try? await Task.sleep(nanoseconds: 60_000_000)
            }

            if !Task.isCancelled {
                self?.showStartupError("Timed out waiting for local engine. Check ~/Library/Logs/TextuAI/backend.log")
            }
        }
    }

    private func loadStudioUI(url: URL) {
        var request = URLRequest(url: url)
        request.cachePolicy = .reloadIgnoringLocalCacheData
        webView.load(request)
    }

    private func revealWebViewIfNeeded() {
        guard !hasRevealedWebView else { return }
        hasRevealedWebView = true

        NSAnimationContext.runAnimationGroup({ context in
            context.duration = 0.22
            context.timingFunction = CAMediaTimingFunction(controlPoints: 0.22, 1.0, 0.36, 1.0)
            webView.animator().alphaValue = 1.0
            splashView.animator().alphaValue = 0.0
        }, completionHandler: { [weak self] in
            Task { @MainActor in
                self?.splashView.isHidden = true
            }
        })
    }

    private func showStartupError(_ message: String) {
        splashStatusLabel.stringValue = message
        splashStatusLabel.textColor = NSColor(red: 0.937, green: 0.267, blue: 0.267, alpha: 0.92)
    }

    // MARK: - Window & UI Construction

    private func setupWindow() {
        let initialRect = NSRect(x: 0, y: 0, width: 1280, height: 820)
        let styleMask: NSWindow.StyleMask = [
            .titled,
            .closable,
            .miniaturizable,
            .resizable,
            .fullSizeContentView,
        ]

        let win = NSWindow(
            contentRect: initialRect,
            styleMask: styleMask,
            backing: .buffered,
            defer: false
        )
        win.title = "TextuAI"
        win.titlebarAppearsTransparent = true
        win.titleVisibility = .hidden
        win.isMovableByWindowBackground = true
        win.backgroundColor = obsidianColor
        win.isOpaque = true
        win.appearance = NSAppearance(named: .darkAqua)
        win.minSize = NSSize(width: 980, height: 640)
        win.isReleasedWhenClosed = false
        win.center()
        win.setFrameAutosaveName("TextuAIMainWindow")

        let rootView = NSView(frame: initialRect)
        rootView.wantsLayer = true
        rootView.layer?.backgroundColor = obsidianColor.cgColor
        win.contentView = rootView

        // Configure WKWebView with native flag + windowDrag handler injected at document start
        let config = WKWebViewConfiguration()
        let userContent = WKUserContentController()
        userContent.add(self, name: "windowDrag")
        userContent.add(self, name: "windowZoom")
        let nativeScript = WKUserScript(
            source: "window.TEXTUAI_NATIVE = true;",
            injectionTime: .atDocumentStart,
            forMainFrameOnly: false
        )
        userContent.addUserScript(nativeScript)
        config.userContentController = userContent
        config.preferences.setValue(true, forKey: "developerExtrasEnabled")

        let wv = WKWebView(frame: rootView.bounds, configuration: config)
        wv.translatesAutoresizingMaskIntoConstraints = false
        wv.uiDelegate = self
        wv.navigationDelegate = self
        wv.alphaValue = 0.0
        wv.setValue(false, forKey: "drawsBackground")
        rootView.addSubview(wv)

        // Minimal obsidian splash overlay
        let splash = NSView(frame: rootView.bounds)
        splash.translatesAutoresizingMaskIntoConstraints = false
        splash.wantsLayer = true
        splash.layer?.backgroundColor = obsidianColor.cgColor

        let titleLabel = NSTextField(labelWithString: "TextuAI")
        titleLabel.translatesAutoresizingMaskIntoConstraints = false
        titleLabel.font = NSFont.systemFont(ofSize: 28, weight: .medium)
        titleLabel.textColor = alabasterColor
        titleLabel.alignment = .center

        let statusLabel = NSTextField(labelWithString: "")
        statusLabel.translatesAutoresizingMaskIntoConstraints = false
        statusLabel.font = NSFont.systemFont(ofSize: 12, weight: .regular)
        statusLabel.textColor = secondaryTextColor
        statusLabel.alignment = .center
        statusLabel.lineBreakMode = .byWordWrapping
        statusLabel.maximumNumberOfLines = 3

        splash.addSubview(titleLabel)
        splash.addSubview(statusLabel)
        rootView.addSubview(splash)

        NSLayoutConstraint.activate([
            wv.topAnchor.constraint(equalTo: rootView.topAnchor),
            wv.bottomAnchor.constraint(equalTo: rootView.bottomAnchor),
            wv.leadingAnchor.constraint(equalTo: rootView.leadingAnchor),
            wv.trailingAnchor.constraint(equalTo: rootView.trailingAnchor),

            splash.topAnchor.constraint(equalTo: rootView.topAnchor),
            splash.bottomAnchor.constraint(equalTo: rootView.bottomAnchor),
            splash.leadingAnchor.constraint(equalTo: rootView.leadingAnchor),
            splash.trailingAnchor.constraint(equalTo: rootView.trailingAnchor),

            titleLabel.centerXAnchor.constraint(equalTo: splash.centerXAnchor),
            titleLabel.centerYAnchor.constraint(equalTo: splash.centerYAnchor, constant: -6),

            statusLabel.topAnchor.constraint(equalTo: titleLabel.bottomAnchor, constant: 12),
            statusLabel.centerXAnchor.constraint(equalTo: splash.centerXAnchor),
            statusLabel.widthAnchor.constraint(lessThanOrEqualToConstant: 460),
        ])

        self.window = win
        self.webView = wv
        self.splashView = splash
        self.splashStatusLabel = statusLabel

        win.makeKeyAndOrderFront(nil)
    }

    // MARK: - Native Main Menu

    private func setupMainMenu() {
        let mainMenu = NSMenu()

        // App Menu (TextuAI)
        let appMenuItem = NSMenuItem()
        let appMenu = NSMenu(title: "TextuAI")
        appMenu.addItem(
            withTitle: "About TextuAI",
            action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)),
            keyEquivalent: ""
        )
        let checkForUpdatesItem = appMenu.addItem(
            withTitle: "Check for Updates…",
            action: #selector(handleCheckForUpdates(_:)),
            keyEquivalent: ""
        )
        checkForUpdatesItem.target = self
        appMenu.addItem(.separator())
        appMenu.addItem(
            withTitle: "Hide TextuAI",
            action: #selector(NSApplication.hide(_:)),
            keyEquivalent: "h"
        )
        let hideOthersItem = appMenu.addItem(
            withTitle: "Hide Others",
            action: #selector(NSApplication.hideOtherApplications(_:)),
            keyEquivalent: "h"
        )
        hideOthersItem.keyEquivalentModifierMask = [.command, .option]
        appMenu.addItem(
            withTitle: "Show All",
            action: #selector(NSApplication.unhideAllApplications(_:)),
            keyEquivalent: ""
        )
        appMenu.addItem(.separator())
        appMenu.addItem(
            withTitle: "Quit TextuAI",
            action: #selector(NSApplication.terminate(_:)),
            keyEquivalent: "q"
        )
        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        // File Menu
        let fileMenuItem = NSMenuItem()
        let fileMenu = NSMenu(title: "File")
        let openItem = fileMenu.addItem(
            withTitle: "Open…",
            action: #selector(handleOpenCommand(_:)),
            keyEquivalent: "o"
        )
        openItem.target = self
        fileMenuItem.submenu = fileMenu
        mainMenu.addItem(fileMenuItem)

        // Edit Menu (enables native Cmd+Z / Cmd+X / Cmd+C / Cmd+V / Cmd+A in WKWebView)
        let editMenuItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        let redoItem = editMenu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "z")
        redoItem.keyEquivalentModifierMask = [.command, .shift]
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)

        // Window Menu
        let windowMenuItem = NSMenuItem()
        let windowMenu = NSMenu(title: "Window")
        windowMenu.addItem(
            withTitle: "Minimize",
            action: #selector(NSWindow.performMiniaturize(_:)),
            keyEquivalent: "m"
        )
        windowMenu.addItem(
            withTitle: "Zoom",
            action: #selector(NSWindow.performZoom(_:)),
            keyEquivalent: ""
        )
        windowMenu.addItem(.separator())
        windowMenu.addItem(
            withTitle: "Close",
            action: #selector(NSWindow.performClose(_:)),
            keyEquivalent: "w"
        )
        windowMenuItem.submenu = windowMenu
        mainMenu.addItem(windowMenuItem)

        // Help Menu
        let helpMenuItem = NSMenuItem()
        let helpMenu = NSMenu(title: "Help")
        let quickGuideItem = helpMenu.addItem(
            withTitle: "Quick Guide",
            action: #selector(handleQuickGuide(_:)),
            keyEquivalent: "?"
        )
        quickGuideItem.target = self
        helpMenuItem.submenu = helpMenu
        mainMenu.addItem(helpMenuItem)

        NSApp.mainMenu = mainMenu
        NSApp.windowsMenu = windowMenu
        NSApp.helpMenu = helpMenu
    }

    @objc private func handleOpenCommand(_ sender: Any?) {
        webView?.evaluateJavaScript("window.TextuAI?.triggerOpenDialog?.();", completionHandler: nil)
    }

    @objc private func handleCheckForUpdates(_ sender: Any?) {
        webView?.evaluateJavaScript("window.TextuAI?.checkForUpdates?.();", completionHandler: nil)
    }

    @objc private func handleQuickGuide(_ sender: Any?) {
        webView?.evaluateJavaScript("window.TextuAI?.openQuickGuide?.();", completionHandler: nil)
    }

    // MARK: - WKUIDelegate (Native NSOpenPanel for <input type="file">)

    func webView(
        _ webView: WKWebView,
        runOpenPanelWith parameters: WKOpenPanelParameters,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping @MainActor @Sendable ([URL]?) -> Void
    ) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.resolvesAliases = true

        if let hostWindow = window {
            panel.beginSheetModal(for: hostWindow) { response in
                completionHandler(response == .OK ? panel.urls : nil)
            }
        } else {
            panel.begin { response in
                completionHandler(response == .OK ? panel.urls : nil)
            }
        }
    }

    // MARK: - WKNavigationDelegate

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        revealWebViewIfNeeded()
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        revealWebViewIfNeeded()
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping @MainActor @Sendable (WKNavigationActionPolicy) -> Void
    ) {
        if navigationAction.shouldPerformDownload {
            decisionHandler(.download)
            return
        }

        if let url = navigationAction.request.url,
           let scheme = url.scheme?.lowercased(),
           (scheme == "http" || scheme == "https"),
           let host = url.host?.lowercased(),
           host != "127.0.0.1" && host != "localhost" {
            NSWorkspace.shared.open(url)
            decisionHandler(.cancel)
            return
        }

        decisionHandler(.allow)
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationResponse: WKNavigationResponse,
        decisionHandler: @escaping @MainActor @Sendable (WKNavigationResponsePolicy) -> Void
    ) {
        if let httpResponse = navigationResponse.response as? HTTPURLResponse {
            for (rawKey, rawValue) in httpResponse.allHeaderFields {
                if let key = rawKey as? String,
                   key.caseInsensitiveCompare("Content-Disposition") == .orderedSame,
                   let value = rawValue as? String,
                   value.localizedCaseInsensitiveContains("attachment") {
                    decisionHandler(.download)
                    return
                }
            }
        }

        if !navigationResponse.canShowMIMEType {
            decisionHandler(.download)
            return
        }

        decisionHandler(.allow)
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        activeDownloads.insert(download)
        download.delegate = self
    }

    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) {
        activeDownloads.insert(download)
        download.delegate = self
    }

    // MARK: - WKDownloadDelegate (Native NSSavePanel)

    func download(
        _ download: WKDownload,
        decideDestinationUsing response: URLResponse,
        suggestedFilename: String,
        completionHandler: @escaping @MainActor @Sendable (URL?) -> Void
    ) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedFilename.isEmpty ? "output.txt" : suggestedFilename
        panel.canCreateDirectories = true

        if let hostWindow = window {
            panel.beginSheetModal(for: hostWindow) { response in
                completionHandler(response == .OK ? panel.url : nil)
            }
        } else {
            panel.begin { response in
                completionHandler(response == .OK ? panel.url : nil)
            }
        }
    }

    func downloadDidFinish(_ download: WKDownload) {
        activeDownloads.remove(download)
    }

    func download(_ download: WKDownload, didFailWithError error: Error, resumeData: Data?) {
        activeDownloads.remove(download)
    }

    // MARK: - WKScriptMessageHandler (Native Window Drag & Zoom)

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let win = window else { return }
        if message.name == "windowDrag" {
            if let event = NSApp.currentEvent {
                win.performDrag(with: event)
            }
        } else if message.name == "windowZoom" {
            win.performZoom(nil)
        }
    }
}

// MARK: - Entry Point

MainActor.assumeIsolated {
    let app = NSApplication.shared
    let appDelegate = TextuAIAppDelegate()
    app.delegate = appDelegate
    app.setActivationPolicy(.regular)
    withExtendedLifetime(appDelegate) {
        app.run()
    }
}
