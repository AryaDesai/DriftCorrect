import Foundation
import XCTest
@testable import DCCore

final class IOAndPipelineTests: XCTestCase {
    var tmp: URL!

    override func setUpWithError() throws {
        tmp = FileManager.default.temporaryDirectory.appendingPathComponent("dctest_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tmp)
    }

    /// Return the samples of a stack as one Float array in (T, C, Z, Y, X) order.
    func samples(_ s: TIFFStack) throws -> [Float] {
        var out: [Float] = []
        for t in 0..<s.t {
            let v = try s.readFrame(t)
            for p in 0..<v.planeCount { out += v.floatPlane(p) }
        }
        return out
    }

    func testReadPythonOMETIFF() throws {
        for c in Ref.cases("tiff") {
            let s = try TIFFStack(url: Ref.url(c["file"] as! String))
            let shape = Ref.shape(c["data"])
            XCTAssertEqual([s.t, s.c, s.z, s.y, s.x], shape, c["file"] as! String)
            XCTAssertEqual(s.metadata.channelNames, c["channels"] as! [String])
            let vox = (c["vox"] as! [NSNumber]).map { $0.doubleValue }
            XCTAssertEqual(s.metadata.voxel, VoxelSize(x: vox[0], y: vox[1], z: vox[2]))
            XCTAssertEqual(s.metadata.timeIncrement, (c["period"] as? NSNumber)?.doubleValue)
            XCTAssertTrue(bitsEqual(try samples(s), Ref.floats(c["data"])), c["file"] as! String)
        }
    }

    func testWriteReadRoundTrip() throws {
        for big in [false, true] {
            let url = tmp.appendingPathComponent("rt_\(big).ome.tif")
            let meta = ImageMetadata.standard(channelNames: ["Venus", "mCherry"], voxel: VoxelSize(x: 0.5, y: 0.5, z: 2), period: 300)
            let w = try OMETIFFWriter(url: url, t: 3, c: 2, z: 2, y: 5, x: 7, type: .uint16, metadata: meta, bigTIFF: big)
            var expected: [Float] = []
            for t in 0..<3 {
                let v = Volume(c: 2, z: 2, y: 5, x: 7, type: .uint16)
                let p = v.storage.raw.assumingMemoryBound(to: UInt16.self)
                for i in 0..<v.elementCount { p[i] = UInt16((i * 37 + t * 1000) % 65536); expected.append(Float(p[i])) }
                try w.writeVolume(v)
            }
            try w.finish()
            let s = try TIFFStack(url: url)
            XCTAssertEqual(s.tiff.isBigTIFF, big)
            XCTAssertEqual([s.t, s.c, s.z, s.y, s.x], [3, 2, 2, 5, 7])
            XCTAssertEqual(s.metadata.channelNames, ["Venus", "mCherry"])
            XCTAssertEqual(s.metadata.timeIncrement, 300)
            XCTAssertEqual(try samples(s), expected)
        }
    }

    func testND2Synthetic() throws {
        for c in Ref.cases("nd2") {
            let f = try ND2File(url: Ref.url(c["file"] as! String))
            let sizes = c["sizes"] as! [String: NSNumber]
            XCTAssertEqual([f.sizeT, f.sizeP, f.sizeZ, f.sizeC, f.sizeY, f.sizeX],
                           ["T", "P", "Z", "C", "Y", "X"].map { sizes[$0]!.intValue })
            XCTAssertEqual(f.channelNames, c["channels"] as! [String])
            let vox = (c["vox"] as! [NSNumber]).map { $0.doubleValue }
            XCTAssertEqual(f.voxelSize, VoxelSize(x: vox[0], y: vox[1], z: vox[2]))
            XCTAssertEqual(f.periodSeconds, (c["period"] as? NSNumber)?.doubleValue)
            // Compare the data in (T, P, Z, C, Y, X) order with the output of the nd2 package.
            let expected = Ref.load(c["data"], as: UInt16.self)
            var got: [UInt16] = []
            for t in 0..<f.sizeT {
                for p in 0..<f.sizeP {
                    let v = try f.readFrame(t: t, p: p)  // The volume is (C, Z, Y, X).
                    for z in 0..<f.sizeZ {
                        for ch in 0..<f.sizeC {
                            let ptr = v.planePointer(c: ch, z: z).assumingMemoryBound(to: UInt16.self)
                            got += UnsafeBufferPointer(start: ptr, count: v.planeElements)
                        }
                    }
                }
            }
            XCTAssertEqual(got, expected, c["file"] as! String)
        }
    }

    func testConvertMatchesPython() throws {
        let conv = Ref.dict("convert")
        let input = tmp.appendingPathComponent("in")
        try FileManager.default.copyItem(at: Ref.url(conv["input"] as! String), to: input)
        let out = tmp.appendingPathComponent("out")
        var opts = ConvertOptions(folder: input)
        opts.outputDirectory = out
        try ConvertPipeline(options: opts, context: .silent()).run()
        let py = Ref.url("convert/python_out")
        for name in conv["python_outputs"] as! [String] {
            let a = try TIFFStack(url: out.appendingPathComponent(name))
            let b = try TIFFStack(url: py.appendingPathComponent(name))
            XCTAssertEqual([a.t, a.c, a.z, a.y, a.x], [b.t, b.c, b.z, b.y, b.x], name)
            XCTAssertEqual(a.metadata.channelNames, b.metadata.channelNames, name)
            XCTAssertEqual(a.metadata.voxel, b.metadata.voxel, name)
            XCTAssertEqual(a.metadata.timeIncrement, b.metadata.timeIncrement, name)
            // Python writes the concatenated files as float32, and the values must be equal.
            XCTAssertEqual(try samples(a), try samples(b), name)
            XCTAssertEqual(a.sampleType, .uint16, name)
        }
    }

    func testConcatOnlyRebuildsConcatenation() throws {
        let conv = Ref.dict("convert")
        let input = tmp.appendingPathComponent("in")
        try FileManager.default.copyItem(at: Ref.url(conv["input"] as! String), to: input)
        let out = tmp.appendingPathComponent("out")
        var opts = ConvertOptions(folder: input)
        opts.outputDirectory = out
        try ConvertPipeline(options: opts, context: .silent()).run()
        let concats = globFiles(out, pattern: "P*_concat.ome.tif")
        XCTAssertFalse(concats.isEmpty)
        var before: [String: [Float]] = [:]
        for url in concats {
            before[url.lastPathComponent] = try samples(TIFFStack(url: url))
            try FileManager.default.removeItem(at: url)
        }

        // Concatenation alone needs no ND2 files and rewrites none of the TIFFs it joins.
        for nd2 in globFiles(input, pattern: "*.nd2") { try FileManager.default.removeItem(at: nd2) }
        opts.concatOnly = true
        try ConvertPipeline(options: opts, context: .silent()).run()
        for (name, expected) in before {
            XCTAssertEqual(try samples(TIFFStack(url: out.appendingPathComponent(name))), expected, name)
        }
    }

    func testMaskCentreMethodMatchesPython() throws {
        // The reference holds the shifts and the output that the original `centroid_align_xy.py` gave for this movie.
        let work = tmp.appendingPathComponent("align")
        try FileManager.default.copyItem(at: Ref.url("align"), to: work)
        let tif = work.appendingPathComponent("P0_concat.ome.tif")
        for c in Ref.cases("align") {
            let yamlName = (c["yaml"] as! String).components(separatedBy: "/").last!
            let flags = c["flags"] as! [String]
            var opts = AlignOptions(source: tif, yaml: work.appendingPathComponent(yamlName))
            opts.xyMethod = .maskCentre
            opts.enlargeCanvas = !flags.contains("--no_enlarge_canvas")
            let r = try AlignPipeline(options: opts, backend: CPUBackend(), movies: nil, context: .silent()).run()
            let expectedShifts = (c["shifts"] as! [[NSNumber]]).map { $0.map { $0.doubleValue } }
            let tolerance = yamlName == "percentile.yaml" ? 0.0051 : 1e-12  // The worker logs 2 decimals.
            for (s, e) in zip(r.shifts[0], expectedShifts) {
                XCTAssertEqual(s.dy, e[0], accuracy: tolerance)
                XCTAssertEqual(s.dx, e[1], accuracy: tolerance)
            }
            let got = try TIFFStack(url: r.tiffs[0])
            XCTAssertEqual(try samples(got).map { UInt16($0) }, Ref.load(c["expected"], as: UInt16.self), "\(yamlName) \(flags)")
        }
    }

    func testOrderedPipelineKeepsOrder() throws {
        var seen: [Int] = []
        try orderedPipeline(count: 200, width: 8, context: nil, produce: { i -> Int in
            usleep(UInt32((i * 7919) % 500))
            return i * 2
        }, consume: { i, v in
            XCTAssertEqual(v, i * 2)
            seen.append(i)
        })
        XCTAssertEqual(seen, Array(0..<200))
    }

    func testLZWAndPackBits() throws {
        // Encode a repetitive text with a small LZW encoder and decode it again.
        let input: [UInt8] = Array("TOBEORNOTTOBEORTOBEORNOT#TOBEORNOTTOBEORTOBEORNOT".utf8)
        let encoded = lzwEncode(input)
        XCTAssertEqual(try Decompress.lzw(encoded, expected: input.count), input)
        let packed: [UInt8] = [0xFE, 0xAA, 0x02, 0x80, 0x00, 0x2A, 0xFD, 0xAA, 0x03, 0x80, 0x00, 0x2A, 0x22, 0xF7, 0xAA]
        let unpacked = try Decompress.packBits(packed, expected: 24)
        XCTAssertEqual(unpacked, [0xAA, 0xAA, 0xAA, 0x80, 0x00, 0x2A, 0xAA, 0xAA, 0xAA, 0xAA, 0x80, 0x00, 0x2A, 0x22,
                                  0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA])
    }

    /// A reference TIFF LZW encoder for the decoder test. Codes start at the most significant bit and use early change.
    func lzwEncode(_ data: [UInt8]) -> [UInt8] {
        var dict: [[UInt8]: Int] = [:]
        for i in 0..<256 { dict[[UInt8(i)]] = i }
        var next = 258, width = 9
        var bits: [Bool] = []
        func put(_ code: Int) { for k in stride(from: width - 1, through: 0, by: -1) { bits.append((code >> k) & 1 == 1) } }
        put(256)
        var w: [UInt8] = []
        for b in data {
            let wc = w + [b]
            if dict[wc] != nil { w = wc; continue }
            put(dict[w]!)
            dict[wc] = next; next += 1
            if next >= (1 << width) && width < 12 { width += 1 }  // This is the encoder side of the early change of TIFF.
            w = [b]
        }
        if !w.isEmpty { put(dict[w]!) }
        put(257)
        var out = [UInt8](repeating: 0, count: (bits.count + 7) / 8)
        for (i, bit) in bits.enumerated() where bit { out[i / 8] |= UInt8(0x80 >> (i % 8)) }
        return out
    }

    /// The sizes, the time step and the time of each timepoint come out in micrometres and seconds, whatever units the
    /// OME-XML names. A size in a unit that is not a length is left out.
    func testOMEUnitsBecomeMicrometresAndSeconds() throws {
        let xml = """
        <OME><Image><Pixels DimensionOrder="XYZCT" Type="uint16" SizeX="4" SizeY="4" SizeZ="1" SizeC="1" SizeT="2" \
        PhysicalSizeX="250" PhysicalSizeXUnit="nm" PhysicalSizeY="0.25" PhysicalSizeZ="3" PhysicalSizeZUnit="pixel" \
        TimeIncrement="30000" TimeIncrementUnit="ms"><Channel Name="GFP"/><TiffData/>\
        <Plane TheC="0" TheT="0" TheZ="0" DeltaT="0" DeltaTUnit="min"/>\
        <Plane TheC="0" TheT="1" TheZ="0" DeltaT="0.5" DeltaTUnit="min"/></Pixels></Image></OME>
        """
        let m = OMEXML.metadata(from: try XCTUnwrap(OMEXML.parse(xml)), channelCount: 1)
        XCTAssertEqual(m.physicalSizeX, 0.25)
        XCTAssertEqual(m.physicalSizeY, 0.25)
        XCTAssertNil(m.physicalSizeZ)
        XCTAssertEqual(m.timeIncrement, 30)
        XCTAssertEqual(m.timeOffsets, [0, 30])
        // Fiji writes the micro sign escaped, and names minutes as min.
        XCTAssertEqual(Units.micrometres("\\u00B5m"), 1)
        XCTAssertEqual(Units.seconds("min"), 60)
        XCTAssertNil(Units.micrometres("pixel"))
    }

    /// A file that stores 0 between frames gets the median gap between its frame times. Joined files keep their frame
    /// times, and each later file starts one measured step after the file before it.
    func testTimeStepIsMeasuredFromTheFrameTimes() throws {
        var urls: [URL] = []
        for (name, times) in [("a.ome.tif", [0.0, 47, 95]), ("b.ome.tif", [0.5, 47.5, 94.5])] {
            var meta = ImageMetadata.standard(channelNames: ["GFP"], voxel: VoxelSize(x: 1, y: 1, z: 1), period: 0)
            meta.timeOffsets = times
            let url = tmp.appendingPathComponent(name)
            let w = try OMETIFFWriter(url: url, t: 3, c: 1, z: 2, y: 8, x: 8, type: .uint16, metadata: meta)
            for _ in 0..<3 { try w.writeVolume(Volume(c: 1, z: 2, y: 8, x: 8, type: .uint16)) }
            try w.finish()
            urls.append(url)
        }
        let first = try TIFFStack(url: urls[0]).metadata
        XCTAssertEqual(first.timeIncrement, 0)
        XCTAssertEqual(first.timeStep, 47.5)
        // The second file starts 47.5 s after the last timepoint of the first, which is at 95 s.
        let joined = tmp.appendingPathComponent("joined.ome.tif")
        try TIFFConcat.concatenate(urls, to: joined, context: .silent())
        let m = try TIFFStack(url: joined).metadata
        XCTAssertEqual(m.timeOffsets, [0, 47, 95, 142.5, 189.5, 236.5])
        XCTAssertEqual(m.timeStep, 47)
        // A stored time between frames above 0 is used as it is.
        var stored = first
        stored.timeIncrement = 95
        XCTAssertEqual(stored.timeStep, 95)
    }

    /// A file without colours gets them from its wavelengths, then from its channel names, then in Fiji's order. A
    /// transmitted light channel stays gray. The wavelengths are written into OME-XML and read back.
    func testColoursAreChosenWhenTheFileStoresNone() throws {
        func ends(_ d: [ChannelDisplay]) -> [[UInt8]] { d.map { [$0.endColour.red, $0.endColour.green, $0.endColour.blue] } }
        XCTAssertEqual(ends(ChannelDisplay.guessed(names: ["GFP", "RFP", "Cy5", "TD"], excitations: nil, emissions: nil)),
                       [[0, 255, 0], [255, 0, 0], [255, 0, 255], [255, 255, 255]])
        // The excitation decides before the name, and channels with neither take Fiji's order.
        XCTAssertEqual(ends(ChannelDisplay.guessed(names: ["GFP", "a", "b"], excitations: [405, nil, nil], emissions: nil)),
                       [[0, 0, 255], [255, 0, 0], [0, 255, 0]])
        // One channel without anything to decide stays gray.
        XCTAssertEqual(ends(ChannelDisplay.guessed(names: ["ch0"], excitations: nil, emissions: nil)), [[255, 255, 255]])

        var m = ImageMetadata(channelNames: ["GFP", "TD"])
        m.excitationWavelengths = [488, nil]
        m.emissionWavelengths = [499, nil]
        let xml = OMEXML.build(t: 1, c: 2, z: 1, y: 4, x: 4, type: .uint16, metadata: m)
        let back = OMEXML.metadata(from: try XCTUnwrap(OMEXML.parse(xml)), channelCount: 2)
        XCTAssertEqual(back.excitationWavelengths, [488, nil])
        XCTAssertEqual(back.emissionWavelengths, [499, nil])
    }
}
