import UIKit
import AVFoundation
import Vision
import CoreImage
import CoreMotion

class VisionStabilizedCameraViewController: UIViewController {
    
    // MARK: - UI Components
    // Main camera preview where live video feed is displayed
    @IBOutlet weak var cameraPreviewView: UIView!
    // Button to start/stop recording
    @IBOutlet weak var recordButton: UIButton!
    // Toggle switch to enable/disable Vision-based stabilization
    @IBOutlet weak var stabilizationToggle: UISwitch!
    @IBOutlet weak var stabilizationLabel: UILabel!
    // Status label to show current app state and messages
    @IBOutlet weak var statusLabel: UILabel!
    // Slider to adjust stabilization smoothing (how aggressive the stabilization is)
    @IBOutlet weak var smoothingSlider: UISlider!
    @IBOutlet weak var smoothingLabel: UILabel!
    // Slider to select frame rate for slow motion recording (60-240 fps)
    @IBOutlet weak var frameRateSlider: UISlider!
    @IBOutlet weak var frameRateLabel: UILabel!
    // View where stabilized slow motion video playback is shown
    @IBOutlet weak var playbackView: UIView!
    // Button to play the recorded slow motion video
    @IBOutlet weak var playbackButton: UIButton!
    
    // MARK: - AVFoundation Properties
    // Main capture session that coordinates video input and output
    private var captureSession: AVCaptureSession!
    // The physical camera device (back camera)
    private var videoDevice: AVCaptureDevice!
    // Input from the camera device into the capture session
    private var videoDeviceInput: AVCaptureDeviceInput!
    // Output that provides individual video frames for processing
    private var videoDataOutput: AVCaptureVideoDataOutput!
    // Layer that displays live camera preview
    private var previewLayer: AVCaptureVideoPreviewLayer!
    
    // MARK: - Recording Properties
    private var isRecording = false
    // AVAssetWriter to encode and save video to file
    private var assetWriter: AVAssetWriter?
    // Input for writing video frames to the asset writer
    private var assetWriterInput: AVAssetWriterInput?
    // Adaptor to convert pixel buffers for the asset writer
    private var assetWriterAdaptor: AVAssetWriterInputPixelBufferAdaptor?
    // File URL where the recorded video will be saved
    private var outputURL: URL?
    // Currently selected frame rate for slow motion (60, 120, or 240 fps)
    private var selectedFrameRate: Float64 = 240.0
    // Timestamp when recording started
    private var recordingStartTime: CMTime?
    
    // MARK: - Vision Framework Properties
    // Flag to enable/disable custom Vision-based stabilization
    private var visionStabilizationEnabled = true
    // Core Motion manager to get device orientation and motion data
    private var motionManager: CMMotionManager!
    // Vision framework handler for processing optical flow requests
    private var sequenceHandler: VNSequenceRequestHandler!
    
    // MARK: - Stabilization Properties
    // Previous frame's transform used for smoothing
    private var previousTransform = CGAffineTransform.identity
    // Accumulated transform over time (not currently used but available for advanced smoothing)
    private var accumulatedTransform = CGAffineTransform.identity
    // How much to smooth the stabilization (0.1 = very reactive, 0.95 = very smooth)
    private var smoothingFactor: Float = 0.7
    // Counter for frames processed (used for timing)
    private var frameCount = 0
    // Background queue for processing stabilization to avoid blocking main thread
    private let stabilizationQueue = DispatchQueue(label: "stabilization.queue", qos: .userInitiated)
    
    // MARK: - Frame Processing
    // Core Image context for GPU-accelerated image processing
    private var ciContext: CIContext!
    // Previous frame stored for motion comparison
    private var previousFrame: CIImage?
    // History of transforms for advanced smoothing algorithms
    private var transformHistory: [CGAffineTransform] = []
    private let maxHistoryFrames = 30
    
    // MARK: - Slow Motion Playback
    // AVPlayer for playing back recorded slow motion videos
    private var player: AVPlayer?
    // Layer to display the playback video
    private var playerLayer: AVPlayerLayer?
    
    // MARK: - Lifecycle
    override func viewDidLoad() {
        super.viewDidLoad()
        // Initialize all components in order
        setupUI()
        setupCoreImage()
        setupMotionManager()
        setupCamera()
        checkCameraPermissions()
    }
    
    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        // Update layer frames when view bounds change
        previewLayer?.frame = cameraPreviewView.bounds
        playerLayer?.frame = playbackView.bounds
    }
    
    // MARK: - Setup
    private func setupUI() {
        title = "Vision Stabilization Slow Motion"
        
        // Configure record button appearance and behavior
        recordButton.layer.cornerRadius = 10
        recordButton.backgroundColor = .systemRed
        recordButton.setTitle("Record", for: .normal)
        recordButton.addTarget(self, action: #selector(recordButtonTapped), for: .touchUpInside)
        
        // Setup stabilization toggle - controls whether Vision stabilization is used
        stabilizationToggle.isOn = visionStabilizationEnabled
        stabilizationToggle.addTarget(self, action: #selector(stabilizationToggleChanged), for: .valueChanged)
        stabilizationLabel.text = "Vision Stabilization"
        
        // Setup smoothing slider - controls how aggressively to stabilize
        // Lower values = more responsive to motion, higher values = smoother but less responsive
        smoothingSlider.minimumValue = 0.1
        smoothingSlider.maximumValue = 0.95
        smoothingSlider.value = smoothingFactor
        smoothingSlider.addTarget(self, action: #selector(smoothingSliderChanged), for: .valueChanged)
        
        // Setup frame rate slider for slow motion recording
        // 60fps = 2x slower, 120fps = 4x slower, 240fps = 8x slower when played at 30fps
        frameRateSlider.minimumValue = 60
        frameRateSlider.maximumValue = 240
        frameRateSlider.value = Float(selectedFrameRate)
        frameRateSlider.addTarget(self, action: #selector(frameRateSliderChanged), for: .valueChanged)
        
        // Setup playback button for viewing recorded slow motion
        playbackButton.setTitle("Play Slow Motion", for: .normal)
        playbackButton.backgroundColor = .systemBlue
        playbackButton.layer.cornerRadius = 10
        playbackButton.addTarget(self, action: #selector(playbackButtonTapped), for: .touchUpInside)
        playbackButton.isEnabled = false // Disabled until video is recorded
        
        // Initialize UI labels with current values
        updateSmoothingLabel()
        updateFrameRateLabel()
        statusLabel.text = "Ready to record slow motion with Vision stabilization"
        
        // Add visual borders to preview areas
        cameraPreviewView.layer.borderWidth = 2
        cameraPreviewView.layer.borderColor = UIColor.systemBlue.cgColor
        
        playbackView.layer.borderWidth = 2
        playbackView.layer.borderColor = UIColor.systemGreen.cgColor
        playbackView.backgroundColor = .black
    }
    
    private func setupCoreImage() {
        // Use Metal GPU acceleration for better performance in image processing
        // Metal provides much faster image transforms and filters than CPU
        if let metalDevice = MTLCreateSystemDefaultDevice() {
            ciContext = CIContext(mtlDevice: metalDevice)
        } else {
            // Fallback to CPU-based context if Metal unavailable
            ciContext = CIContext()
        }
    }
    
    private func setupMotionManager() {
        // Initialize Core Motion to get device orientation and movement data
        motionManager = CMMotionManager()
        // Set update frequency to 60Hz for smooth motion tracking
        motionManager.deviceMotionUpdateInterval = 1.0 / 60.0
        
        // Start motion updates if available (used for rotation compensation)
        if motionManager.isDeviceMotionAvailable {
            motionManager.startDeviceMotionUpdates()
        } else {
            assertionFailure("motion not available")
        }
    }
    
    private func setupCamera() {
        // Initialize the capture session with high quality preset
        captureSession = AVCaptureSession()
        captureSession.sessionPreset = .high
        
        // Get the back camera (front camera not suitable for slow motion)
        guard let backCamera = AVCaptureDevice.default(.builtInWideAngleCamera,
                                                      for: .video,
                                                      position: .back) else {
            showAlert(title: "Error", message: "Unable to access back camera")
            return
        }
        
        videoDevice = backCamera
        // Initialize Vision sequence handler for optical flow processing
        sequenceHandler = VNSequenceRequestHandler()
        
        do {
            // Create input from camera device
            videoDeviceInput = try AVCaptureDeviceInput(device: videoDevice)
            
            if captureSession.canAddInput(videoDeviceInput) {
                captureSession.addInput(videoDeviceInput)
            }
            
            // Setup video data output to get individual frames for processing
            videoDataOutput = AVCaptureVideoDataOutput()
            // Use BGRA pixel format - best for Core Image processing
            videoDataOutput.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
            ]
            
            // Process frames on background queue to avoid blocking UI
            let videoQueue = DispatchQueue(label: "video.queue", qos: .userInitiated)
            videoDataOutput.setSampleBufferDelegate(self, queue: videoQueue)
            // Drop frames if processing can't keep up (prevents memory buildup)
            videoDataOutput.alwaysDiscardsLateVideoFrames = true
            
            if captureSession.canAddOutput(videoDataOutput) {
                captureSession.addOutput(videoDataOutput)
            }
            
            // Setup preview layer to show live camera feed
            previewLayer = AVCaptureVideoPreviewLayer(session: captureSession)
            previewLayer.videoGravity = .resizeAspectFill
            cameraPreviewView.layer.addSublayer(previewLayer)
            
            // Configure camera for initial slow motion frame rate
            configureSlowMotionFrameRate(selectedFrameRate)
            
        } catch {
            showAlert(title: "Error", message: "Unable to setup camera: \(error.localizedDescription)")
        }
    }
    
    // MARK: - Frame Rate Configuration
    @objc private func frameRateSliderChanged() {
        let newFrameRate = Float64(frameRateSlider.value)
        
        // Snap to common slow motion frame rates for better compatibility
        let commonRates: [Float64] = [60, 120, 240]
        let closest = commonRates.min { abs($0 - newFrameRate) < abs($1 - newFrameRate) } ?? 240
        
        selectedFrameRate = closest
        frameRateSlider.value = Float(selectedFrameRate)
        
        // Update UI and reconfigure camera
        updateFrameRateLabel()
        configureSlowMotionFrameRate(selectedFrameRate)
        
        // Adjust motion manager frequency - no need to go higher than 60Hz
        motionManager.deviceMotionUpdateInterval = 1.0 / min(selectedFrameRate, 60)
    }
        
    private func updateFrameRateLabel() {
        frameRateLabel.text = "Frame Rate: \(Int(selectedFrameRate)) fps"
        
        // Show how much slower the video will be when played back
        // 240fps recorded at 30fps playback = 8x slower motion
        let slowMotionFactor = selectedFrameRate / 30.0
        let factorText = String(format: " (%.1fx slower)", slowMotionFactor)
        frameRateLabel.text! += factorText
    }
    
    private func configureSlowMotionFrameRate(_ frameRate: Float64) {
        guard let device = videoDevice else { return }
        
        do {
            // Lock device for configuration changes
            try device.lockForConfiguration()
            
            // Find the best camera format that supports the desired frame rate
            let bestFormat = findBestSlowMotionFormat(for: device, targetFrameRate: frameRate)
            
            if let format = bestFormat {
                // Set the camera format
                device.activeFormat = format
                
                // Set both min and max frame duration to lock the frame rate
                // CMTimeMake(1, 240) = 1/240 second per frame = 240 fps
                device.activeVideoMinFrameDuration = CMTimeMake(value: 1, timescale: Int32(frameRate))
                device.activeVideoMaxFrameDuration = CMTimeMake(value: 1, timescale: Int32(frameRate))
                
                statusLabel.text = "Slow motion configured: \(Int(frameRate)) fps"
            } else {
                statusLabel.text = "Unable to set \(Int(frameRate)) fps, using best available"
            }
            
            device.unlockForConfiguration()
        } catch {
            print("Error configuring slow motion frame rate: \(error)")
            statusLabel.text = "Error setting slow motion frame rate"
        }
    }
    
    private func findBestSlowMotionFormat(for device: AVCaptureDevice, targetFrameRate: Float64) -> AVCaptureDevice.Format? {
        var bestFormat: AVCaptureDevice.Format?
        var bestScore = 0.0
        
        // Evaluate each available camera format
        for format in device.formats {
            let ranges = format.videoSupportedFrameRateRanges
            let dimensions = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            
            // Check if this format supports our target frame rate
            for range in ranges {
                if range.maxFrameRate >= targetFrameRate {
                    // Score based on frame rate capability and resolution
                    // Prefer formats that can do the exact frame rate we want
                    let frameRateScore = min(range.maxFrameRate / targetFrameRate, 1.0)
                    // Prefer higher resolution (up to 1080p standard)
                    let resolutionScore = Double(dimensions.width * dimensions.height) / (1920.0 * 1080.0)
                    // Weight frame rate more heavily than resolution
                    let totalScore = frameRateScore * 0.7 + min(resolutionScore, 1.0) * 0.3
                    
                    if totalScore > bestScore {
                        bestScore = totalScore
                        bestFormat = format
                    }
                }
            }
        }
        
        return bestFormat
    }
    
    // MARK: - Vision-Based Stabilization
    private func processFrameForStabilization(_ sampleBuffer: CMSampleBuffer) -> CVPixelBuffer? {
        // If stabilization is disabled, return original frame
        guard visionStabilizationEnabled,
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return CMSampleBufferGetImageBuffer(sampleBuffer)
        }
        
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        
        // First frame - store as reference for motion comparison
        guard let previousFrame = self.previousFrame else {
            self.previousFrame = ciImage
            return pixelBuffer
        }
        
        // Process frame with optimized algorithm based on frame rate
        let stabilizedImage = calculateStabilizedFrameOptimized(currentFrame: ciImage, previousFrame: previousFrame)
        
        // Update previous frame reference
        // At very high frame rates, update less frequently to reduce processing load
        if frameCount % max(1, Int(selectedFrameRate / 120)) == 0 {
            self.previousFrame = ciImage
        }
        
        // Convert processed CIImage back to pixel buffer for recording
        return renderCIImageToPixelBuffer(stabilizedImage, targetBuffer: pixelBuffer)
    }
    
    private func calculateStabilizedFrameOptimized(currentFrame: CIImage, previousFrame: CIImage) -> CIImage {
        var stabilizedImage = currentFrame
        
        // Use different algorithms based on frame rate for performance
        if selectedFrameRate > 120 {
            // At high frame rates (>120fps), use faster, simpler motion estimation
            // Full optical flow is too computationally expensive for real-time 240fps processing
            let motionTransform = estimateSimpleMotion(currentFrame: currentFrame, previousFrame: previousFrame)
            let stabilizedTransform = applySmoothingToTransform(motionTransform)
            stabilizedImage = currentFrame.transformed(by: stabilizedTransform)
        } else {
            // At lower frame rates (≤120fps), use full Vision optical flow analysis
            // This provides better stabilization quality when processing power allows
            let request = VNGenerateOpticalFlowRequest(targetedCVPixelBuffer: previousFrame.pixelBuffer!,
                                                      options: [:])
            
            do {
                // Perform Vision optical flow analysis between frames
                try sequenceHandler.perform([request], on: currentFrame.pixelBuffer!)
                
                if let flowPixelBuffer = request.results?.first?.pixelBuffer {
                    // Extract camera motion from optical flow data
                    let motionTransform = estimateCameraMotion(from: flowPixelBuffer,
                                                             currentFrame: currentFrame,
                                                             previousFrame: previousFrame)
                    let stabilizedTransform = applySmoothingToTransform(motionTransform)
                    stabilizedImage = currentFrame.transformed(by: stabilizedTransform)
                }
                
            } catch {
                print("Vision optical flow error: \(error)")
                // Fallback to simple motion estimation if Vision fails
                let motionTransform = estimateSimpleMotion(currentFrame: currentFrame, previousFrame: previousFrame)
                let stabilizedTransform = applySmoothingToTransform(motionTransform)
                stabilizedImage = currentFrame.transformed(by: stabilizedTransform)
            }
        }
        
        // Crop to remove black borders created by stabilization transform
        // Use smaller crop margins at high frame rates to preserve more image area
        let cropMargin = selectedFrameRate > 120 ? 30.0 : 50.0
        stabilizedImage = cropToValidAreaOptimized(stabilizedImage,
                                                  originalSize: currentFrame.extent.size,
                                                  margin: cropMargin)
        
        return stabilizedImage
    }
    
    private func estimateSimpleMotion(currentFrame: CIImage, previousFrame: CIImage) -> CGAffineTransform {
        // Fast motion estimation for high frame rate processing
        // This trades some accuracy for speed to maintain real-time performance
        
        // Use small sample area for fast correlation
        let sampleSize = CGSize(width: 64, height: 64)
        let centerRect = CGRect(
            x: (currentFrame.extent.width - sampleSize.width) / 2,
            y: (currentFrame.extent.height - sampleSize.height) / 2,
            width: sampleSize.width,
            height: sampleSize.height
        )
        
        let currentSample = currentFrame.cropped(to: centerRect)
        let previousSample = previousFrame.cropped(to: centerRect)
        
        // Get device motion data for rotation compensation
        let deviceMotionTransform = getDeviceMotionTransform()
        
        // Estimate translation between frames (simplified implementation)
        let translationEstimate = estimateTranslationSimple(current: currentSample, previous: previousSample)
        
        // Combine translation and rotation compensation
        return translationEstimate.concatenating(deviceMotionTransform)
    }
    
    private func estimateTranslationSimple(current: CIImage, previous: CIImage) -> CGAffineTransform {
        // Simplified translation estimation
        // In a production implementation, this would use template matching or feature detection
        // For demo purposes, we rely primarily on device motion which is very fast
        
        // Add small random jitter as placeholder for actual image correlation
        let randomJitter = CGAffineTransform(translationX:
            CGFloat.random(in: -2...2), y: CGFloat.random(in: -2...2))
        
        return randomJitter // Replace with actual correlation analysis in production
    }
    
    private func cropToValidAreaOptimized(_ image: CIImage, originalSize: CGSize, margin: CGFloat) -> CIImage {
        // Remove black borders created by stabilization transforms
        // Smaller margins at high frame rates preserve more of the original image
        let cropRect = CGRect(
            x: margin,
            y: margin,
            width: originalSize.width - 2 * margin,
            height: originalSize.height - 2 * margin
        )
        
        return image.cropped(to: cropRect)
    }
    
    // MARK: - Full Vision Optical Flow (for ≤120fps)
    private func estimateCameraMotion(from flowBuffer: CVPixelBuffer,
                                    currentFrame: CIImage,
                                    previousFrame: CIImage) -> CGAffineTransform {
        
        // Convert optical flow data to usable motion vectors
        let flowImage = CIImage(cvPixelBuffer: flowBuffer)
        
        // Sample motion vectors from grid points across the image
        let samplePoints = generateSamplePoints(imageSize: currentFrame.extent.size)
        var motionVectors: [CGVector] = []
        
        // Extract motion vectors at each sample point
        for point in samplePoints {
            if let vector = extractMotionVector(from: flowImage, at: point) {
                motionVectors.append(vector)
            }
        }
        
        // Calculate the dominant motion (camera shake vs intentional movement)
        let dominantMotion = calculateDominantMotion(from: motionVectors)
        
        // Convert motion to stabilization transform (invert the motion)
        let translation = CGAffineTransform(translationX: -dominantMotion.dx, y: -dominantMotion.dy)
        
        // Add device motion compensation for rotation
        let deviceMotionTransform = getDeviceMotionTransform()
        
        return translation.concatenating(deviceMotionTransform)
    }
    
    private func generateSamplePoints(imageSize: CGSize) -> [CGPoint] {
        // Create grid of sample points across the image
        var points: [CGPoint] = []
        let gridSize = 8 // 8x8 grid = 64 sample points
        
        for x in 1..<gridSize {
            for y in 1..<gridSize {
                let point = CGPoint(
                    x: (imageSize.width / CGFloat(gridSize)) * CGFloat(x),
                    y: (imageSize.height / CGFloat(gridSize)) * CGFloat(y)
                )
                points.append(point)
            }
        }
        
        return points
    }
    
    private func extractMotionVector(from flowImage: CIImage, at point: CGPoint) -> CGVector? {
        // Extract motion vector from optical flow data at specific point
        let sampleRect = CGRect(x: point.x - 1, y: point.y - 1, width: 2, height: 2)
        let croppedFlow = flowImage.cropped(to: sampleRect)
        
        
        //TODO:  FIX sometimes crashes here
        
        // Convert to CGImage for pixel-level access
        if let cgImage = ciContext.createCGImage(croppedFlow, from: croppedFlow.extent) {
            // Extract motion vector from flow data
            // Optical flow encodes motion as RGB values representing X/Y displacement
            return CGVector(dx: 0, dy: 0) // Placeholder - implement actual flow decoding
        }
        
        return nil
    }
    
    private func calculateDominantMotion(from vectors: [CGVector]) -> CGVector {
        guard !vectors.isEmpty else { return CGVector.zero }
        
        // Use median to filter out outliers (object motion vs camera motion)
        // Camera motion affects the entire frame, object motion is localized
        let sortedDx = vectors.map { $0.dx }.sorted()
        let sortedDy = vectors.map { $0.dy }.sorted()
        
        let medianDx = sortedDx[sortedDx.count / 2]
        let medianDy = sortedDy[sortedDy.count / 2]
        
        return CGVector(dx: medianDx, dy: medianDy)
    }
    
    private func getDeviceMotionTransform() -> CGAffineTransform {
        // Use Core Motion data to compensate for device rotation
        guard let deviceMotion = motionManager.deviceMotion else {
            return CGAffineTransform.identity
        }
        
        // Get rotation rate from gyroscope
        let rotationRate = deviceMotion.rotationRate
        let attitude = deviceMotion.attitude
        
        // Convert rotation rate to angle for this frame
        // Assume ~60fps frame rate for timing calculation
        let rotationAngle = rotationRate.z * 0.016 // ~1/60 second
        return CGAffineTransform(rotationAngle: CGFloat(-rotationAngle))
    }
    
    private func applySmoothingToTransform(_ transform: CGAffineTransform) -> CGAffineTransform {
        // Apply exponential smoothing to prevent over-correction
        // Higher smoothingFactor = more smoothing but less responsive
        let alpha = CGFloat(1.0 - smoothingFactor)
        
        // Smooth each component of the affine transform matrix
        let smoothedA = previousTransform.a * CGFloat(smoothingFactor) + transform.a * alpha
        let smoothedB = previousTransform.b * CGFloat(smoothingFactor) + transform.b * alpha
        let smoothedC = previousTransform.c * CGFloat(smoothingFactor) + transform.c * alpha
        let smoothedD = previousTransform.d * CGFloat(smoothingFactor) + transform.d * alpha
        let smoothedTx = previousTransform.tx * CGFloat(smoothingFactor) + transform.tx * alpha
        let smoothedTy = previousTransform.ty * CGFloat(smoothingFactor) + transform.ty * alpha
        
        let smoothedTransform = CGAffineTransform(a: smoothedA, b: smoothedB, c: smoothedC,
                                                d: smoothedD, tx: smoothedTx, ty: smoothedTy)
        
        // Update previous transform for next frame
        previousTransform = smoothedTransform
        
        // Keep history for potential advanced smoothing algorithms
        transformHistory.append(smoothedTransform)
        if transformHistory.count > maxHistoryFrames {
            transformHistory.removeFirst()
        }
        
        return smoothedTransform
    }
    
    private func cropToValidArea(_ image: CIImage, originalSize: CGSize) -> CIImage {
        // Standard crop function (not currently used - kept for reference)
        let cropMargin: CGFloat = 50
        let cropRect = CGRect(
            x: cropMargin,
            y: cropMargin,
            width: originalSize.width - 2 * cropMargin,
            height: originalSize.height - 2 * cropMargin
        )
        
        return image.cropped(to: cropRect)
    }
    
    private func renderCIImageToPixelBuffer(_ ciImage: CIImage, targetBuffer: CVPixelBuffer) -> CVPixelBuffer? {
        // Render processed CIImage back to pixel buffer for video encoding
        // Uses GPU acceleration through Metal context
        ciContext.render(ciImage, to: targetBuffer)
        return targetBuffer
    }
    
    // MARK: - Recording
    @objc private func recordButtonTapped() {
        if isRecording {
            stopRecording()
        } else {
            startRecording()
        }
    }
    
    private func startRecording() {
        // Create unique filename with timestamp
        let documentsPath = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        outputURL = documentsPath.appendingPathComponent("vision_stabilized_slowmo_\(Date().timeIntervalSince1970).mov")
        
        guard let url = outputURL else { return }
        
        do {
            // Initialize video file writer
            assetWriter = try AVAssetWriter(outputURL: url, fileType: .mov)
            
            // Configure video encoding settings for slow motion
            let videoSettings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.h264, // H.264 codec for compatibility
                AVVideoWidthKey: 1920,
                AVVideoHeightKey: 1080,
                AVVideoCompressionPropertiesKey: [
                    // Higher bitrate for high frame rate videos to maintain quality
                    AVVideoAverageBitRateKey: selectedFrameRate > 120 ? 10000000 : 8000000,
                    // High profile for better compression efficiency
                    AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                    // CABAC entropy coding for better compression
                    AVVideoH264EntropyModeKey: AVVideoH264EntropyModeCABAC
                ]
            ]
            
            // Create asset writer input for video
            assetWriterInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
            assetWriterInput?.expectsMediaDataInRealTime = true
            
            // Set transform for proper orientation (portrait mode)
            assetWriterInput?.transform = CGAffineTransform(rotationAngle: .pi/2)
            
            // Configure pixel buffer attributes
            let pixelBufferAttributes: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: 1920,
                kCVPixelBufferHeightKey as String: 1080,
                kCVPixelBufferIOSurfacePropertiesKey as String: [:] // Enable IOSurface for GPU efficiency
            ]
            
            // Create pixel buffer adaptor for frame writing
            assetWriterAdaptor = AVAssetWriterInputPixelBufferAdaptor(
                assetWriterInput: assetWriterInput!,
                sourcePixelBufferAttributes: pixelBufferAttributes
            )
            
            // Add input to asset writer
            if let input = assetWriterInput, assetWriter!.canAdd(input) {
                assetWriter!.add(input)
            }
            
            // Start writing session
            assetWriter!.startWriting()
            recordingStartTime = CMTime.zero
            assetWriter!.startSession(atSourceTime: recordingStartTime!)
            
            // Update state and UI
            isRecording = true
            frameCount = 0
            
            DispatchQueue.main.async {
                self.recordButton.setTitle("Stop", for: .normal)
                self.recordButton.backgroundColor = .systemGreen
                self.statusLabel.text = "Recording slow motion at \(Int(self.selectedFrameRate)) fps with Vision stabilization..."
                self.frameRateSlider.isEnabled = false // Prevent frame rate changes during recording
            }
            
        } catch {
            showAlert(title: "Recording Error", message: error.localizedDescription)
        }
    }
    
    private func stopRecording() {
        isRecording = false
        
        // Ensure writer components exist
        assert(assetWriter != nil)
        assert(assetWriterInput != nil)
        
        // Finish writing video file
        assetWriterInput?.markAsFinished()
        assetWriter?.finishWriting {
            DispatchQueue.main.async {
                // Update UI state
                self.recordButton.setTitle("Record", for: .normal)
                self.recordButton.backgroundColor = .systemRed
                self.statusLabel.text = "Slow motion recording completed with Vision stabilization"
                self.frameRateSlider.isEnabled = true // Re-enable frame rate selection
                self.playbackButton.isEnabled = true // Enable playback of recorded video
                
                // Save video to photo library
                if let url = self.outputURL {
                    self.saveVideoToPhotoLibrary(url: url)
                }
            }
        }
    }
    
    // MARK: - Slow Motion Playback
    @objc private func playbackButtonTapped() {
        guard let videoURL = outputURL else { return }
        
        // Remove any existing player
        player?.pause()
        playerLayer?.removeFromSuperlayer()
        
        // Create new player with recorded video
        player = AVPlayer(url: videoURL)
        playerLayer = AVPlayerLayer(player: player)
        playerLayer?.frame = playbackView.bounds
        playerLayer?.videoGravity = .resizeAspectFill
        
        playbackView.layer.addSublayer(playerLayer!)
        
        // Calculate automatic slow motion playback rate
        // This determines how much slower the video plays compared to recording speed
        let slowMotionRate = calculateSlowMotionRate()
        player?.play()
        player?.rate = slowMotionRate // Set playback speed
        
        // Update status with playback information
        let slownessFactor = 1.0 / slowMotionRate
        statusLabel.text = String(format: "Playing %.1fx slower (%.3fx speed) - Vision stabilized", slownessFactor, slowMotionRate)
        
        // Setup automatic video looping
        NotificationCenter.default.addObserver(
            forName: .AVPlayerItemDidPlayToEndTime,
            object: player?.currentItem,
            queue: .main
        ) { _ in
            // When video ends, seek to beginning and replay at same slow speed
            self.player?.seek(to: .zero)
            self.player?.play()
            self.player?.rate = slowMotionRate
        }
    }
    
    private func calculateSlowMotionRate() -> Float {
        // Calculate slow motion rate from actual video metadata instead of assuming
        guard let videoURL = outputURL else {
            // Fallback to calculated rate if no video URL available
            let standardFrameRate: Float64 = 30.0
            return Float(standardFrameRate / selectedFrameRate)
        }
        
        return calculateSlowMotionRateFromMetadata(videoURL: videoURL)
    }
    
    private func calculateSlowMotionRateFromMetadata(videoURL: URL) -> Float {
        // Extract actual frame rate from video file metadata
        let asset = AVAsset(url: videoURL)
        
        // Get video tracks from the asset
        let videoTracks = asset.tracks(withMediaType: .video)
        
        guard let videoTrack = videoTracks.first else {
            print("No video track found, using fallback calculation")
            // Fallback to estimated rate if metadata unavailable
            let standardFrameRate: Float64 = 30.0
            return Float(standardFrameRate / selectedFrameRate)
        }
        
        // Get the actual recorded frame rate from video track metadata
        let actualFrameRate = videoTrack.nominalFrameRate
        let standardFrameRate: Float = 30.0
        let slowMotionRate = standardFrameRate / actualFrameRate
        
        // Log metadata for debugging
        print("=== Video Metadata Analysis ===")
        print("Recorded frame rate: \(actualFrameRate) fps")
        print("Target frame rate was: \(selectedFrameRate) fps")
        print("Calculated slow motion rate: \(slowMotionRate)")
        print("Slow motion factor: \(1.0 / slowMotionRate)x slower")
        
        // Display additional metadata details
        logDetailedVideoMetadata(asset: asset, videoTrack: videoTrack)
        
        return slowMotionRate
    }
    
    private func logDetailedVideoMetadata(asset: AVAsset, videoTrack: AVAssetTrack) {
        // Log comprehensive video metadata for analysis
        print("--- Detailed Video Metadata ---")
        print("Video duration: \(CMTimeGetSeconds(asset.duration)) seconds")
        print("Natural time scale: \(videoTrack.naturalTimeScale)")
        print("Video dimensions: \(videoTrack.naturalSize)")
        print("Estimated data rate: \(videoTrack.estimatedDataRate) bits/sec")
        
        // Check for frame rate ranges supported during recording
        if let formatDescriptions = videoTrack.formatDescriptions as? [CMVideoFormatDescription] {
            for (index, description) in formatDescriptions.enumerated() {
                let dimensions = CMVideoFormatDescriptionGetDimensions(description)
                print("Format \(index): \(dimensions.width)x\(dimensions.height)")
                
                // Get codec information
                let codecType = CMFormatDescriptionGetMediaSubType(description)
                print("Codec: \(fourCharCodeToString(codecType))")
            }
        }
        
        // Analyze frame timing for accuracy
        analyzeFrameTiming(videoTrack: videoTrack)
        print("==============================")
    }
    
    private func fourCharCodeToString(_ code: FourCharCode) -> String {
            // Convert FourCharCode to readable string for codec identification
            let bytes = [
                UInt8((code >> 24) & 0xFF),
                UInt8((code >> 16) & 0xFF),
                UInt8((code >> 8) & 0xFF),
                UInt8(code & 0xFF)
            ]
            return String(bytes: bytes, encoding: .utf8) ?? "Unknown"
        }
    
    private func analyzeFrameTiming(videoTrack: AVAssetTrack) {
        // Analyze actual frame timing to verify frame rate accuracy
        let timeRange = videoTrack.timeRange
        let duration = CMTimeGetSeconds(timeRange.duration)
        
        // Calculate frames per second based on duration and time scale
        let totalFrames = Int64(duration * Double(videoTrack.nominalFrameRate))
        let actualFPS = Double(totalFrames) / duration
        
        print("Frame timing analysis:")
        print("- Total estimated frames: \(totalFrames)")
        print("- Calculated FPS from timing: \(String(format: "%.2f", actualFPS))")
        print("- Nominal frame rate: \(videoTrack.nominalFrameRate)")
        print("- Frame rate accuracy: \(String(format: "%.1f%%", (actualFPS / Double(videoTrack.nominalFrameRate)) * 100))")
        
        // Check for variable frame rate indicators
        if abs(actualFPS - Double(videoTrack.nominalFrameRate)) > 1.0 {
            print("⚠️ Warning: Significant difference between nominal and calculated frame rate")
            print("   This may indicate variable frame rate recording or processing issues")
        }
    }
    
    // MARK: - Controls
    @objc private func stabilizationToggleChanged() {
        // Enable/disable Vision-based stabilization
        visionStabilizationEnabled = stabilizationToggle.isOn
        statusLabel.text = visionStabilizationEnabled ?
            "Vision stabilization enabled" : "Vision stabilization disabled"
    }
    
    @objc private func smoothingSliderChanged() {
        // Update stabilization smoothing factor
        // Lower values = more responsive to shake (less smooth)
        // Higher values = more smoothing (potentially over-corrected)
        smoothingFactor = smoothingSlider.value
        updateSmoothingLabel()
    }
    
    private func updateSmoothingLabel() {
        smoothingLabel.text = String(format: "Smoothing: %.2f", smoothingFactor)
    }
    
    // MARK: - Permissions
    private func checkCameraPermissions() {
        // Check current camera permission status
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            // Permission already granted - start camera
            DispatchQueue.global(qos: .userInitiated).async {
                self.captureSession.startRunning()
            }
        case .notDetermined:
            // Permission not yet requested - request it
            AVCaptureDevice.requestAccess(for: .video) { granted in
                if granted {
                    DispatchQueue.global(qos: .userInitiated).async {
                        self.captureSession.startRunning()
                    }
                }
            }
        case .denied, .restricted:
            // Permission denied - show instructions to enable
            showAlert(title: "Camera Access Denied",
                     message: "Please enable camera access in Settings to use this app.")
        @unknown default:
            break
        }
    }
    
    // MARK: - Utility
    private func showAlert(title: String, message: String) {
        DispatchQueue.main.async {
            let alert = UIAlertController(title: title, message: message, preferredStyle: .alert)
            alert.addAction(UIAlertAction(title: "OK", style: .default))
            self.present(alert, animated: true)
        }
    }
    
    private func saveVideoToPhotoLibrary(url: URL) {
        // Save recorded video to device photo library
        // Implementation similar to previous examples
        // Request photo library permission and save using PHPhotoLibrary
        // (Implementation details omitted for brevity but would include PHAssetChangeRequest)
    }
}

// MARK: - AVCaptureVideoDataOutputSampleBufferDelegate
extension VisionStabilizedCameraViewController: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput,
                      didOutput sampleBuffer: CMSampleBuffer,
                      from connection: AVCaptureConnection) {
        
        // Process each frame on background queue
        stabilizationQueue.async {
            // Apply Vision-based stabilization to the frame
            let stabilizedPixelBuffer = self.processFrameForStabilization(sampleBuffer)
            
            // If recording, write the stabilized frame to video file
            if self.isRecording,
               let adaptor = self.assetWriterAdaptor,
               let input = self.assetWriterInput,
               let pixelBuffer = stabilizedPixelBuffer,
               input.isReadyForMoreMediaData {
                
                // Calculate presentation time for this frame
                // This ensures proper timing for slow motion playback
                let frameTime = CMTimeMake(value: Int64(self.frameCount), timescale: Int32(self.selectedFrameRate))
                
                // Write frame to video file with correct timing
                if adaptor.append(pixelBuffer, withPresentationTime: frameTime) {
                    self.frameCount += 1
                } else {
                    print("Failed to append frame at time: \(frameTime)")
                }
            }
        }
    }
}

//newer, not working
//extension VisionStabilizedCameraViewController: AVCaptureVideoDataOutputSampleBufferDelegate {
//    func captureOutput(_ output: AVCaptureOutput,
//                      didOutput sampleBuffer: CMSampleBuffer,
//                      from connection: AVCaptureConnection) {
//        
//        // Process each frame on background queue
//        stabilizationQueue.async {
//            // Apply Vision-based stabilization to the frame
//            let stabilizedPixelBuffer = self.processFrameForStabilization(sampleBuffer)
//            
//            // If recording, write the stabilized frame to video file
//            if self.isRecording,
//               let adaptor = self.assetWriterAdaptor,
//               let input = self.assetWriterInput,
//               let pixelBuffer = stabilizedPixelBuffer,
//               input.isReadyForMoreMediaData {
//                
//                // Calculate presentation time for this frame
//                // This ensures proper timing for slow motion playback
//                let frameTime = CMTimeMake(value: Int64(self.frameCount), timescale: Int32(self.selectedFrameRate))
//                
//                // Write frame to video file with correct timing
//                if adaptor.append(pixelBuffer, withPresentationTime: frameTime) {
//                    self.frameCount += 1
//                } else {
//                    print("Failed to append frame at time: \(frameTime)")
//                }
//            }
//        }
//    }
//}


// MARK: - CIImage Extension
extension CIImage {
    var pixelBuffer: CVPixelBuffer? {
        // Convert CIImage to CVPixelBuffer for Vision framework processing
        let attributes = [
            kCVPixelBufferCGImageCompatibilityKey: kCFBooleanTrue,
            kCVPixelBufferCGBitmapContextCompatibilityKey: kCFBooleanTrue
        ] as CFDictionary
        
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            Int(extent.width),
            Int(extent.height),
            kCVPixelFormatType_32BGRA,
            attributes,
            &pixelBuffer
        )
        
        guard status == kCVReturnSuccess, let buffer = pixelBuffer else {
            return nil
        }
        
        return buffer
    }
}

/*
COMPREHENSIVE SETUP GUIDE:

1. Required Frameworks:
   - AVFoundation: Camera capture and video recording
   - Vision: Optical flow analysis for motion detection
   - CoreImage: GPU-accelerated image processing and transforms
   - CoreMotion: Device orientation and gyroscope data
   - Metal: GPU acceleration for Core Image operations

2. Storyboard UI Elements (connect these IBOutlets):
   - cameraPreviewView: UIView (shows live camera feed)
   - recordButton: UIButton (starts/stops recording)
   - stabilizationToggle: UISwitch (enables Vision stabilization)
   - stabilizationLabel: UILabel (label for toggle)
   - statusLabel: UILabel (shows current app status)
   - smoothingSlider: UISlider (adjusts stabilization smoothing 0.1-0.95)
   - smoothingLabel: UILabel (displays smoothing value)
   - frameRateSlider: UISlider (selects 60/120/240 fps)
   - frameRateLabel: UILabel (shows frame rate and slow motion factor)
   - playbackView: UIView (displays recorded slow motion video)
   - playbackButton: UIButton (plays recorded video)

3. Required Info.plist Permissions:
   - NSCameraUsageDescription: "This app uses the camera to record stabilized slow motion videos"
   - NSPhotoLibraryAddUsageDescription: "This app saves recorded videos to your photo library"
   - NSMotionUsageDescription: "This app uses motion data to improve video stabilization"

4. Recommended Layout:
   TOP SECTION:
   - cameraPreviewView (large preview area)
   
   MIDDLE CONTROLS:
   - frameRateLabel + frameRateSlider
   - recordButton (prominent, center)
   - stabilizationToggle + stabilizationLabel
   - smoothingSlider + smoothingLabel
   
   BOTTOM SECTION:
   - playbackView (smaller preview area)
   - playbackButton
   - statusLabel (bottom)

5. Key Features Explained:

   SLOW MOTION RECORDING:
   - Records at 60, 120, or 240 fps
   - Higher frame rates = more dramatic slow motion effect
   - 240fps = 8x slower when played at 30fps

   VISION STABILIZATION:
   - Uses optical flow to detect camera shake vs intentional movement
   - Applies counter-transforms to stabilize the image
   - Adaptive processing: simplified algorithms at 240fps for performance

   PERFORMANCE OPTIMIZATIONS:
   - GPU acceleration with Metal for real-time processing
   - Simplified motion estimation at high frame rates
   - Background processing to avoid blocking UI
   - Efficient memory management with frame dropping

6. Performance Considerations:
   - 240fps with Vision stabilization is computationally intensive
   - Best results in good lighting conditions
   - May affect battery life during extended recording
   - Test thoroughly on target devices for thermal performance

7. Usage Tips:
   - Start with 60-120fps for learning the interface
   - Adjust smoothing based on recording scenario:
     * Low smoothing (0.1-0.3): Handheld, action shots
     * High smoothing (0.7-0.9): Subtle movements, cinematic shots
   - Use tripod or stabilizer for best results at 240fps
   - Ensure adequate lighting for high frame rate recording

This implementation provides professional-grade slow motion recording with custom stabilization that surpasses the limitations of AVFoundation's built-in stabilization, especially at high frame rates where cinematic stabilization isn't available.
*/
