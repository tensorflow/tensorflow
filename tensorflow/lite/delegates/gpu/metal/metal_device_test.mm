/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensorflow/lite/delegates/gpu/metal/metal_device.h"

#import <Metal/Metal.h>
#import <XCTest/XCTest.h>

#include "tensorflow/lite/delegates/gpu/common/gpu_info.h"
#include "tensorflow/lite/delegates/gpu/common/task/tensor_desc.h"
#include "tensorflow/lite/delegates/gpu/metal/metal_spatial_tensor.h"

namespace {

using ::tflite::gpu::AppleGpu;
using ::tflite::gpu::AppleInfo;
using ::tflite::gpu::GpuInfo;
using ::tflite::gpu::TensorStorageType;
using ::tflite::gpu::metal::GetFastestStorageType;
using ::tflite::gpu::metal::MetalDevice;

}  // namespace

@interface TFLFakeMetalDevice : NSObject
@property(nonatomic, copy, readonly) NSString* name;
- (instancetype)initWithName:(NSString*)name maxAppleFamily:(NSInteger)maxAppleFamily;
- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily API_AVAILABLE(macos(10.15), ios(13.0), tvos(13.0));
- (MTLSize)maxThreadsPerThreadgroup;
- (NSUInteger)maxBufferLength;
@end

@implementation TFLFakeMetalDevice {
  NSInteger _maxAppleFamily;
}

- (instancetype)initWithName:(NSString*)name maxAppleFamily:(NSInteger)maxAppleFamily {
  if (self = [super init]) {
    _name = [name copy];
    _maxAppleFamily = maxAppleFamily;
  }
  return self;
}

- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily API_AVAILABLE(macos(10.15), ios(13.0), tvos(13.0)) {
  const NSInteger apple1 = static_cast<NSInteger>(MTLGPUFamilyApple1);
  return _maxAppleFamily >= 1 && gpuFamily >= apple1 && gpuFamily < apple1 + _maxAppleFamily;
}

- (MTLSize)maxThreadsPerThreadgroup {
  return MTLSizeMake(1024, 1024, 64);
}

- (NSUInteger)maxBufferLength {
  return 256 * 1024 * 1024;
}

@end

namespace {
id<MTLDevice> MakeStubMetalDevice(NSString* name, NSInteger max_apple_family) {
  return static_cast<id<MTLDevice>>([[TFLFakeMetalDevice alloc] initWithName:name
                                                              maxAppleFamily:max_apple_family]);
}
}  // namespace

@interface MetalDeviceTest : XCTestCase
@end

@implementation MetalDeviceTest

- (void)testUnlistedAppleGpusResolveViaSupportsFamily {
  for (int family = 1; family <= 10; ++family) {
    MetalDevice device(MakeStubMetalDevice(@"Apple Unlisted GPU", family));
    const GpuInfo& info = device.GetInfo();
    XCTAssertEqual(info.apple_info.gpu_type, AppleGpu::kUnknown);
    XCTAssertEqual(info.apple_info.gpu_family, static_cast<AppleInfo::Family>(family));
    XCTAssertEqual(info.metal_info.image2d_max_width, family <= 2 ? 8192 : 16384);
    XCTAssertEqual(GetFastestStorageType(info),
                   family <= 2 ? TensorStorageType::TEXTURE_2D : TensorStorageType::BUFFER);
  }
}

- (void)testUnlistedFutureAndUnsupportedAppleGpus {
  MetalDevice future(MakeStubMetalDevice(@"Apple A21 Pro GPU", /*max_apple_family=*/11));
  XCTAssertEqual(future.GetInfo().apple_info.gpu_family, AppleInfo::Family::kApple10);
  XCTAssertTrue(future.GetInfo().apple_info.IsSIMDMatMulSupported());

  MetalDevice unsupported(MakeStubMetalDevice(@"Apple Unknown GPU", /*max_apple_family=*/0));
  XCTAssertEqual(unsupported.GetInfo().apple_info.gpu_family, AppleInfo::Family::kApple3);
  XCTAssertFalse(unsupported.GetInfo().apple_info.IsSIMDMatMulSupported());
}

- (void)testKnownLegacyAndNilDevices {
  MetalDevice legacy(MakeStubMetalDevice(@"Apple A8 GPU", /*max_apple_family=*/9));
  XCTAssertEqual(legacy.GetInfo().apple_info.gpu_type, AppleGpu::kA8);
  XCTAssertEqual(legacy.GetInfo().apple_info.gpu_family, AppleInfo::Family::kApple2);

  MetalDevice nil_device(nil);
  XCTAssertTrue(nil_device.GetInfo().IsApiMetal());
  XCTAssertFalse(nil_device.GetInfo().IsApple());
}

@end
