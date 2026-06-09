/*
 * GStreamer OpenCV display Plugin
 * Register with IFrameProcessor (ProcessingPipeline.register_processor) 
 * and IDisplayOverlay (ProcessingOverlay.register_processor)
 * 
 * NOT forget to modify requirement and comply first to use sink.
 * 
 * Copyright (C) 2026 Wenjie Zhou
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later
 * version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the
 * Free Software Foundation, Inc., 51 Franklin Street, Fifth Floor,
 * Boston, MA 02110-1301 USA
 */

#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include <atomic>
#include <vector>
#include <thread>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <queue>
#include <condition_variable>

#include "gstopencvdisplaysink.hpp"

GST_DEBUG_CATEGORY_STATIC(gst_opencv_display_sink_debug);
#define GST_CAT_DEFAULT gst_opencv_display_sink_debug

/* ─── Constants ─── */
/* frame Datagrams: */
/* Version (V): 2 bits */
/* The version field shall be set to 2.(current version set to 0.01) */
static constexpr uint8_t VERSION = 1;

/* Padding (P): 1 bit */
/* Set to '0'. Padding shall not be used. */

/* Extension (X): 1 bit */
/* This field is not used for this payload type, and shall be set to 0 */

/* CSRC Count (CC): 4 bits */
/* This field shall be set to 0. */
/* Note: There are no CSRC lists present in the Datagrams. */

/* Marker (M): 1 bit */
/* This field is not used for this payload type, and shall be set to 0 */

/* Payload Type (PT): 7 bits */
/* If a Dynamic Payload Type is used, then the value should be set to 99 decimal. Alternatively, */
/* payload types may be set by other means in accordance with IETF RFC 3550.(current set to 0) */

/* Sequence Number (SN): 16 bits */
/* This field use to calculate sequence. */

/* Timestamp (TS): 32 bits */
/* The timestamp shall be set to the value of the clock at the instant the frame Datagram is */
/* received. For senders which lack access to the media clock, an approximate value may */
/* be generated based on the timestamps of the later steps of Media Datagrams, providing that this generated */
/* value is no earlier than the timestamp of the last Media Datagram which is protected by that frame Datagram. */

/* rserve Source: 32 bits */
/* reserve and set as 0. */

/* frame data: 2000(w)*1100(h)*4(c)*8(depth) bits */
#ifndef MAX_WIDTH
#define MAX_WIDTH 2000
#endif
#ifndef MAX_HEIGHT
#define MAX_HEIGHT 1100
#endif
static constexpr size_t MAX_FRAME_SIZE = MAX_WIDTH * MAX_HEIGHT * 4;

/* support input:(in get caps, convert) */
enum pixel_format {
    PIXEL_FORMAT_I420,
    PIXEL_FORMAT_YV12,
    PIXEL_FORMAT_NV12,
    PIXEL_FORMAT_NV21,
    PIXEL_FORMAT_RGB,
    PIXEL_FORMAT_BGR,
    PIXEL_FORMAT_RGBA,
    PIXEL_FORMAT_BGRA,
    PIXEL_FORMAT_GRAY,
    PIXEL_FORMAT_RAW
};

/* ─── Output Frame Datagram (contiguous memory block for lock-free queue) ─── */
/* 整个数据结构序列化为连续内存块（便于无锁队列传输） */

#pragma pack(push, 1)
struct frame_datagram_header {
    uint8_t version_cc;       /* upper 2 bits: version, lower 4 bits: CC count; P=0, X=0 implicitly */
    uint8_t m_pt;             /* upper 1 bit: marker (M), lower 7 bits: payload type (PT) */
    uint16_t sequence_number; /* Sequence Number (SN): 16 bits */
    uint32_t timestamp;       /* Timestamp (TS): 32 bits */
    uint32_t reserve_source;  /* rserve Source: 32 bits, reserve and set as 0 */
};
#pragma pack(pop)

/* 注册输入数据结构frame_sturct_in{}，注册时使用标准的帧数据结构。 */
struct frame_struct_in {
    cv::Size size;            /* input frame dimensions */
    GstVideoFormat format;    /* GStreamer video format */
    int stride;               /* row stride in bytes */
    std::vector<uint8_t> data; /* raw frame data buffer */
};

/* 注册输出数据结构frame_struct_out{}, 注册生成的数据结构为： */
/* a data struct{cv::Size_in,cv::Size_out, cv::Mat frame_data_out} */
/* frame_data_out is reserved as std::vector<cv::Mat> which is maxium possibility as 2000*1100 cv_8uc4 image size for not allocation in running */
struct frame_struct_out {
    frame_datagram_header header;              /* frame datagram header */
    cv::Size size_in;                          /* cv::Size_in */
    cv::Size size_out;                         /* cv::Size_out */
    /* frame_data_out is reserved as std::vector<cv::Mat> which is maxium possibility as 2000*1100 cv_8uc4 image size for not allocation in running */
    std::vector<cv::Mat> frame_data_out;       /* pre-allocated frames */
};

/* ─── IFrameProcessor interface ─── */
/* └── 内部按注册顺序调用各 IFrameProcessor::process() */
class IFrameProcessor {
public:
    virtual ~IFrameProcessor() = default;
    /* 任一步返回 false → 管道中断，pf 栈上析构，不推入队列 */
    /* 各 Processor 内部创建的临时 cv::Mat 在 process() 返回时自动析构 */
    virtual bool process(cv::Mat& frame) = 0;
};

/* ─── ResizeProcessor ─── */
/* 目前需要完成的注册 cv::resize（缩放到半分辨率，双线性插值） */
class ResizeProcessor : public IFrameProcessor {
public:
    ResizeProcessor(int output_width, int output_height, int interpolation = cv::INTER_LINEAR)
        : output_width_(output_width)
        , output_height_(output_height)
        , interpolation_(interpolation)
    {
    }

    bool process(cv::Mat& frame) override {
        if (frame.empty()) {
            return false;
        }
        cv::Mat resized;
        cv::resize(frame, resized, cv::Size(output_width_, output_height_), 0, 0, interpolation_);
        frame = resized;
        return true;
    }

private:
    int output_width_;
    int output_height_;
    int interpolation_;
};

/* ─── [预留] IDisplayOverlay interface ─── */
/* └── [预留] 注册 IDisplayOverlay 实例（FPS水印） */
class IDisplayOverlay {
public:
    virtual ~IDisplayOverlay() = default;
    virtual void apply(cv::Mat& frame) = 0;
};

/* ─── Lock-Free SPSC Queue (capacity = 5, newest-only) ─── */
/* 创建无锁SPSC队列（容量5个元素，只存最新帧） */
template <typename T, size_t Capacity = 5>
class SPSCQueue {
public:
    SPSCQueue() : read_idx_(0), write_idx_(0) {
        static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be power of 2");
        buffer_.resize(Capacity);
    }

    /* push到无锁队列（非阻塞，若队列满则覆盖最旧的帧） */
    /* 所有权转移至队列，pf 变为空壳 */
    bool push(T&& item) {
        size_t write = write_idx_.load(std::memory_order_relaxed);
        size_t read = read_idx_.load(std::memory_order_acquire);
        size_t next = (write + 1) & (Capacity - 1);

        if (next == read) {
            /* 若队列满：最旧帧被覆盖，其 cv::Mat 自动析构 */
            /* 丢弃队列中的旧帧（保持队列空或只有最新帧） */
            /* advance read index to drop oldest */
            size_t new_read = (read + 1) & (Capacity - 1);
            read_idx_.store(new_read, std::memory_order_release);
        }

        buffer_[write] = std::move(item);
        write_idx_.store(next, std::memory_order_release);
        return true;
    }

    /* 从无锁队列尝试pop最新帧 */
    /* 从队列尝试获取最新帧（非阻塞） */
    bool try_pop(T& item) {
        size_t read = read_idx_.load(std::memory_order_relaxed);
        size_t write = write_idx_.load(std::memory_order_acquire);

        if (read == write) {
            return false;
        }

        item = std::move(buffer_[read]);
        read_idx_.store((read + 1) & (Capacity - 1), std::memory_order_release);
        return true;
    }

    /* 从无锁队列尝试获取最新帧（非阻塞） */
    /* 清空显示队列 */
    void clear() {
        size_t write = write_idx_.load(std::memory_order_acquire);
        read_idx_.store(write, std::memory_order_release);
    }

private:
    std::vector<T> buffer_;
    std::atomic<size_t> read_idx_;
    std::atomic<size_t> write_idx_;
};

/* ─── Pipeline ─── */
/* 构建处理管道 */
class ProcessingPipeline {
public:
    /* └── 内部按注册顺序调用各 IFrameProcessor::process() */
    void register_processor(std::unique_ptr<IFrameProcessor> processor) {
        processors_.push_back(std::move(processor));
    }

    /* ├── 内部按注册顺序调用各 IFrameProcessor::process() */
    /* ├── 任一步返回 false → 管道中断，pf 栈上析构，不推入队列 */
    /* └── 各 Processor 内部创建的临时 cv::Mat 在 process() 返回时自动析构 */
    bool execute(cv::Mat& frame) {
        for (auto& proc : processors_) {
            if (!proc->process(frame)) {
                return false;  /* 管道中断，pf 栈上析构，不推入队列 */
            }
        }
        return true;
    }

    void clear() {
        processors_.clear();
    }

private:
    std::vector<std::unique_ptr<IFrameProcessor>> processors_;
};

/* ─── Helper functions ─── */

/* 通过自定义的函数char get_render_time()读取系统时间，对char time_stamp[32]通过get_render_time()写入frame_struct_out->Timestamp; */
static char* get_render_time(char* buf, size_t buf_size) {
    auto now = std::chrono::system_clock::now();
    auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    std::snprintf(buf, buf_size, "%lld", static_cast<long long>(now_ms));
    return buf;
}

/* 通过自定义的函数int64 get_render_frame_id()若一秒内超过25帧则抛弃多出的帧，每有一帧输出则id计数器 add 1。 */
/* 对frame_struct_out->Sequence Number通过get_render_frame_id()写入sequence_id,内部自动完成25fps限流和丢弃 */
class FrameIdGenerator {
public:
    FrameIdGenerator() : frame_count_(0), last_second_(0), frames_this_second_(0) {}

    /* 若一秒内超过25帧则抛弃多出的帧，每有一帧输出则id计数器 add 1 */
    int64_t get_render_frame_id() {
        auto now = std::chrono::steady_clock::now();
        auto now_sec = std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count();

        if (now_sec != last_second_) {
            last_second_ = now_sec;
            frames_this_second_ = 0;
        }

        /* 若一秒内超过25帧则抛弃多出的帧 */
        if (frames_this_second_ >= 25) {
            return -1;  /* frame dropped: exceeds 25fps limit */
        }

        frames_this_second_++;
        return ++frame_count_;
    }

private:
    int64_t frame_count_;
    int64_t last_second_;
    int frames_this_second_;
};

/* ─── precede G_DEFINE_TYPE_WITH_PRIVATE ─── */
struct GstOpenCVDisplaySinkPrivate {
    ProcessingPipeline pipeline;
    SPSCQueue<cv::Mat, 8> display_queue;
    std::unique_ptr<std::thread> display_thread;
    std::atomic<bool> running{false};
    std::vector<std::unique_ptr<IDisplayOverlay>> overlays;
    FrameIdGenerator frame_id_gen;
    GstVideoInfo video_info;
    gint input_width;
    gint input_height;
    gint output_width;
    gint output_height;
    bool caps_configured;
};

#define gst_opencv_display_sink_parent_class parent_class
G_DEFINE_TYPE_WITH_PRIVATE(GstOpenCVDisplaySink, gst_opencv_display_sink, GST_TYPE_BASE_SINK);
GST_ELEMENT_REGISTER_DEFINE (opencvdisplaysink, "opencvdisplaysink", GST_RANK_MARGINAL,
    GST_TYPE_OPENCV_DISPLAY_SINK);

/* ─── Helper to get private data ─── */
static inline GstOpenCVDisplaySinkPrivate*
get_private(GstOpenCVDisplaySink* sink) {
    return (GstOpenCVDisplaySinkPrivate*)gst_opencv_display_sink_get_instance_private(sink);
}

static void gst_opencv_display_sink_finalize(GObject* object);
static GstCaps* gst_opencv_display_sink_get_caps(GstBaseSink* bsink, GstCaps* filter);
static gboolean gst_opencv_display_sink_set_caps(GstBaseSink* bsink, GstCaps* caps);

static gboolean gst_opencv_display_sink_start(GstBaseSink* bsink);
static gboolean gst_opencv_display_sink_stop(GstBaseSink* bsink);
static GstFlowReturn gst_opencv_display_sink_render(GstBaseSink* bsink, GstBuffer* buffer);
static gboolean gst_opencv_display_sink_propose_allocation(GstBaseSink* bsink, GstQuery* query);

static GstFlowReturn gst_opencv_display_sink_chain(GstPad* pad, GstBuffer* buf);

/* ─── Caps negotiation ─── */
/* 1. 获得输入的格式时: 从 caps 中读取宽高, 计算半分辨率:g_print("[OpenCVDisplaySink] source: %dx%d → output: %dx%d\n") */
/* 变更输入的格式时: 协商格式时被调用, 从 caps 中读取宽高，计算半分辨率 */

static GstCaps*
gst_opencv_display_sink_get_caps(GstBaseSink* bsink, GstCaps* filter) {
    GstOpenCVDisplaySink* sink = GST_OPENCV_DISPLAY_SINK(bsink);
    GstOpenCVDisplaySinkPrivate* priv = get_private(sink);

    GstCaps* caps = gst_caps_new_empty();

    /* support input:(in get caps, convert) */
    /* RGB formats */
    GstCaps* rgb_caps = gst_caps_from_string(
        "video/x-raw, "
        "format=(string){RGB, BGR, RGBA, BGRA, RGBx, BGRx, xRGB, xBGR, "
        "GRAY8, GRAY16_LE, GRAY16_BE, "
        "I420, YV12, NV12, NV21}, "
        "width=(int)[1," G_STRINGIFY(MAX_WIDTH) "], "
        "height=(int)[1," G_STRINGIFY(MAX_HEIGHT) "], "
        "framerate=(fraction)[0/1, 60/1]");
    gst_caps_append(caps, rgb_caps);

    if (filter) {
        GstCaps* intersection = gst_caps_intersect_full(caps, filter, GST_CAPS_INTERSECT_FIRST);
        gst_caps_unref(caps);
        caps = intersection;
    }

    return caps;
}

static gboolean
gst_opencv_display_sink_set_caps(GstBaseSink* bsink, GstCaps* caps) {
    GstOpenCVDisplaySink* sink = GST_OPENCV_DISPLAY_SINK(bsink);
    GstOpenCVDisplaySinkPrivate* priv = get_private(sink);

    GstVideoInfo info;
    if (!gst_video_info_from_caps(&info, caps)) {
        return FALSE;
    }

    priv->video_info = info;

    /* 从 caps 中读取宽高, 计算半分辨率 */
    priv->input_width = GST_VIDEO_INFO_WIDTH(&info);
    priv->input_height = GST_VIDEO_INFO_HEIGHT(&info);
    priv->output_width = priv->input_width / 2;
    priv->output_height = priv->input_height / 2;

    /* g_print("[OpenCVDisplaySink] source: %dx%d → output: %dx%d\n") */
    g_print("[OpenCVDisplaySink] source: %dx%d → output: %dx%d\n",
            priv->input_width, priv->input_height,
            priv->output_width, priv->output_height);

    priv->caps_configured = true;

    /*   1. 构建处理管道 */
    /*   ├── 注册 ResizeProcessor(output_width, output_height, INTER_LINEAR) */
    priv->pipeline.clear();
    priv->pipeline.register_processor(
        std::make_unique<ResizeProcessor>(priv->output_width, priv->output_height, cv::INTER_LINEAR));
    /*   └── [预留] 注册后处理器（去噪、边缘检测） */
    GST_DEBUG_OBJECT (sink, "OpenCVDisp register img processer");

    /*   2. 创建 OpenCV 窗口 + 创建无锁SPSC队列（容量5个元素，只存最新帧）启动独立的显示线程(output as 25 fps, static int k_OpenCV_Dispay_interval_Ms = 40;) */
    /*   3. 配置显示叠加层 */
    /*   └── [预留] 注册 IDisplayOverlay 实例（FPS水印） */
    GST_DEBUG_OBJECT (sink, "OpenCVDisp register window processer");

    return TRUE;
}

/* ─── Start ─── */
/* 2. 任务开始时: */
/*    1. 构建处理管道 */
/*    ├── 注册 ResizeProcessor(output_width, output_height, INTER_LINEAR) */
/*    └── [预留] 注册后处理器（去噪、边缘检测） */
/*    2. 创建 OpenCV 窗口 + 创建无锁SPSC队列（容量5个元素，只存最新帧）启动启动独立的显示线程(output as 25 fps, static int k_OpenCV_Dispay_interval_Ms = 40;) */
/*    cv::namedWindow("OpenCV Sink")  →  创建窗口 */
/*    while(运行中) { */
/*    从队列尝试获取最新帧（非阻塞） */
/*    if(有新帧) { */
/*        直接使用该帧进行imshow  // 无需加锁复制 */
/*        丢弃队列中的旧帧（保持队列空或只有最新帧） */
/*    } */
/*    cv::waitKey(1) */
/*    控制帧率稳定在25fps（内部计算睡眠时间） */
/*    } */
/*    3. 配置显示叠加层 */
/*    └── [预留] 注册 IDisplayOverlay 实例（FPS水印） */
/*    4. 启动显示线程 */

static void display_thread_loop(GstOpenCVDisplaySinkPrivate* priv) {
    cv::namedWindow("OpenCV Sink", cv::WINDOW_AUTOSIZE);

    static int k_OpenCV_Dispay_interval_Ms = 40;

    while (priv->running.load(std::memory_order_acquire)) {
        /* next_display_time = now + 40ms */
        auto now = std::chrono::steady_clock::now();
        auto next_display_time = now + std::chrono::milliseconds(k_OpenCV_Dispay_interval_Ms);

        cv::Mat frame;
        /* 从队列尝试获取最新帧（非阻塞） */
        if (priv->display_queue.try_pop(frame)) {
            /* 有新帧 */
            /* if(有新帧) { */
            /*     直接使用该帧进行imshow  // 无需加锁复制 */
            /*     丢弃队列中的旧帧（保持队列空或只有最新帧） */
            cv::imshow("OpenCV Sink", frame);
        }
        /* } */
        /* 取不到就跳过，显示窗口保持上一帧画面（或黑屏） */

        cv::waitKey(1);

        /* 精确睡眠到 next_display_time（考虑imshow耗时） */
        auto elapsed = std::chrono::steady_clock::now();
        if (elapsed < next_display_time) {
            std::this_thread::sleep_for(next_display_time - elapsed);
        }
    }

    cv::destroyWindow("OpenCV Sink");
}

static gboolean
gst_opencv_display_sink_start(GstBaseSink* bsink) {
    GstOpenCVDisplaySink* sink = GST_OPENCV_DISPLAY_SINK(bsink);
    GstOpenCVDisplaySinkPrivate* priv = get_private(sink);

    // if (!priv->caps_configured) {
    //     GST_ERROR_OBJECT(sink, "Caps not configured before start");
    //     return FALSE;
    // }

    // /*   1. 构建处理管道 */
    // /*   ├── 注册 ResizeProcessor(output_width, output_height, INTER_LINEAR) */
    // priv->pipeline.clear();
    // priv->pipeline.register_processor(
    //     std::make_unique<ResizeProcessor>(priv->output_width, priv->output_height, cv::INTER_LINEAR));
    // /*   └── [预留] 注册后处理器（去噪、边缘检测） */
    // GST_DEBUG_OBJECT (sink, "OpenCVDisp register img process started");

    // /*   2. 创建 OpenCV 窗口 + 创建无锁SPSC队列（容量5个元素，只存最新帧）启动独立的显示线程(output as 25 fps, static int k_OpenCV_Dispay_interval_Ms = 40;) */
    // /*   3. 配置显示叠加层 */
    // /*   └── [预留] 注册 IDisplayOverlay 实例（FPS水印） */
    // GST_DEBUG_OBJECT (sink, "OpenCVDisp register window process started");

    /*   4. 启动显示线程 */
    priv->running.store(true, std::memory_order_release);
    priv->display_thread = std::make_unique<std::thread>(display_thread_loop, priv);
    GST_DEBUG_OBJECT (sink, "OpenCVDisp sink started");

    return TRUE;
}

/* ─── Stop ─── */
/* 3. 任务停止时: 通知显示线程退出 + join 等待线程结束cv::destroyWindow */
/*    1. 析构 清空显示队列 销毁处理管道 销毁显示叠加层 销毁队列 */

static gboolean
gst_opencv_display_sink_stop(GstBaseSink* bsink) {
    GstOpenCVDisplaySink* sink = GST_OPENCV_DISPLAY_SINK(bsink);
    GstOpenCVDisplaySinkPrivate* priv = get_private(sink);

    /* 通知显示线程退出 */
    priv->running.store(false, std::memory_order_release);

    /* join 等待线程结束 */
    if (priv->display_thread && priv->display_thread->joinable()) {
        priv->display_thread->join();
    }
    priv->display_thread.reset();

    /* 清空显示队列 */
    priv->display_queue.clear();

    /* 销毁处理管道 */
    priv->pipeline.clear();

    /* 销毁显示叠加层 */
    priv->overlays.clear();

    return TRUE;
}

/* ─── Render ─── */
/* 4. 帧渲染时: 原始RGB帧输入 */
/*     → origin_frame_size origin_size写入; */
/*     通过自定义的函数char get_render_time()读取系统时间，对char time_stamp[32]通过get_render_time()写入frame_struct_out->Timestamp; */
/*     通过自定义的函数int64 get_render_frame_id()若一秒内超过25帧则抛弃多出的帧，每有一帧输出则id计数器 add 1。 对frame_struct_out->Sequence Number通过get_render_frame_id()写入sequence_id,内部自动完成25fps限流和丢弃 */
/*     → cv::Mat（buffer深拷贝到cv::Mat） */
/*     → 执行处理管道 */
/*   └── pipeline.execute */
/*       ├── 内部按注册顺序调用各 IFrameProcessor::process() */
/*       ├── 任一步返回 false → 管道中断，pf 栈上析构，不推入队列 */
/*       └── 各 Processor 内部创建的临时 cv::Mat 在 process() 返回时自动析构目前需要完成的注册 cv::resize（缩放到半分辨率，双线性插值） */
/*     → push到无锁队列（非阻塞，若队列满则覆盖最旧的帧） */
/*         所有权转移至队列，pf 变为空壳 */
/*     → 渲染线程工作完成，立即返回（无需关心显示状态） */
/*         若队列满：最旧帧被覆盖，其 cv::Mat 自动析构 */

static GstFlowReturn
gst_opencv_display_sink_render(GstBaseSink* bsink, GstBuffer* buffer) {
    GstOpenCVDisplaySink* sink = GST_OPENCV_DISPLAY_SINK(bsink);
    GstOpenCVDisplaySinkPrivate* priv = get_private(sink);

    /* ── Frame ID check (25fps throttling) ── */
    /* 通过自定义的函数int64 get_render_frame_id()若一秒内超过25帧则抛弃多出的帧 */
    int64_t sequence_id = priv->frame_id_gen.get_render_frame_id();
    if (sequence_id < 0) {
        /* Frame dropped: exceeds 25fps limit */
        /* 若一秒内超过25帧则抛弃多出的帧 */
        return GST_FLOW_OK;
    }

    /* ── GstBuffer → cv::Mat deep copy ── */
    GstMapInfo map;
    if (!gst_buffer_map(buffer, &map, GST_MAP_READ)) {
        GST_ERROR_OBJECT(sink, "Failed to map buffer");
        return GST_FLOW_ERROR;
    }

    /* 原始RGB帧输入 → origin_frame_size origin_size写入 */
    gint width = priv->input_width;
    gint height = priv->input_height;

    cv::Mat frame;
    GstVideoFormat fmt = GST_VIDEO_INFO_FORMAT(&priv->video_info);

    if (fmt == GST_VIDEO_FORMAT_RGB) {
        cv::Mat tmp(height, width, CV_8UC3, map.data, GST_VIDEO_INFO_PLANE_STRIDE(&priv->video_info, 0));
        tmp.copyTo(frame);  /* 深拷贝到cv::Mat */
    } else if (fmt == GST_VIDEO_FORMAT_BGR) {
        cv::Mat tmp(height, width, CV_8UC3, map.data, GST_VIDEO_INFO_PLANE_STRIDE(&priv->video_info, 0));
        cv::cvtColor(tmp, frame, cv::COLOR_BGR2RGB);
    } else if (fmt == GST_VIDEO_FORMAT_RGBA) {
        cv::Mat tmp(height, width, CV_8UC4, map.data, GST_VIDEO_INFO_PLANE_STRIDE(&priv->video_info, 0));
        cv::cvtColor(tmp, frame, cv::COLOR_RGBA2RGB);
    } else if (fmt == GST_VIDEO_FORMAT_BGRA) {
        cv::Mat tmp(height, width, CV_8UC4, map.data, GST_VIDEO_INFO_PLANE_STRIDE(&priv->video_info, 0));
        cv::cvtColor(tmp, frame, cv::COLOR_BGRA2RGB);
    } else if (fmt == GST_VIDEO_FORMAT_GRAY8) {
        cv::Mat tmp(height, width, CV_8UC1, map.data, GST_VIDEO_INFO_PLANE_STRIDE(&priv->video_info, 0));
        cv::cvtColor(tmp, frame, cv::COLOR_GRAY2RGB);
    } else {
        /* Default: try as BGR */
        cv::Mat tmp(height, width, CV_8UC3, map.data, GST_VIDEO_INFO_PLANE_STRIDE(&priv->video_info, 0));
        tmp.copyTo(frame);
    }

    gst_buffer_unmap(buffer, &map);

    /* ── Build output struct ── */
    frame_struct_out frame_out;
    frame_out.size_in = cv::Size(width, height);

    /* 通过自定义的函数char get_render_time()读取系统时间，对char time_stamp[32] */
    char time_stamp[32];
    get_render_time(time_stamp, sizeof(time_stamp));
    /* 通过get_render_time()写入frame_struct_out->Timestamp; */
    frame_out.header.timestamp = static_cast<uint32_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()
        ).count()
    );

    /* 对frame_struct_out->Sequence Number通过get_render_frame_id()写入sequence_id */
    frame_out.header.sequence_number = static_cast<uint16_t>(sequence_id & 0xFFFF);
    frame_out.header.reserve_source = 0;  /* reserve and set as 0 */

    /* ── Execute processing pipeline ── */
    /* 执行处理管道 */
    /* pipeline.execute */
    if (!priv->pipeline.execute(frame)) {
        /* 任一步返回 false → 管道中断，pf 栈上析构，不推入队列 */
        return GST_FLOW_OK;
    }

    frame_out.size_out = cv::Size(frame.cols, frame.rows);

    /* ── Push to display queue ── */
    /* push到无锁队列（非阻塞，若队列满则覆盖最旧的帧） */
    priv->display_queue.push(std::move(frame));
    /* 所有权转移至队列，pf 变为空壳 */

    /* 渲染线程工作完成，立即返回（无需关心显示状态） */
    return GST_FLOW_OK;
}

/* ─── Buffer allocation ─── */
/* Support downstream buffer pool negotiation for performance */
static gboolean
gst_opencv_display_sink_propose_allocation(GstBaseSink* bsink, GstQuery* query) {
    GstOpenCVDisplaySink* sink = GST_OPENCV_DISPLAY_SINK(bsink);
    GstOpenCVDisplaySinkPrivate* priv = get_private(sink);

    gst_query_add_allocation_meta(query, GST_VIDEO_META_API_TYPE, NULL);
    gst_query_add_allocation_pool(query, NULL, priv->video_info.size, 0, 0);

    return TRUE;
}

/* ─── Chain ─── */
/* update caps for buffer (if it's possible to apply gst_buffer_is_writable) */

static GstFlowReturn
gst_opencv_display_sink_chain(GstPad* pad, GstBuffer* buf) {
    GstOpenCVDisplaySink* sink = GST_OPENCV_DISPLAY_SINK(GST_OBJECT_PARENT(pad));

    if (gst_buffer_is_writable(buf)) {
        GstCaps* caps = gst_pad_get_current_caps(pad);
        if (caps) {
            gst_opencv_display_sink_set_caps(GST_BASE_SINK(sink), caps);
            gst_caps_unref(caps);
        }
    }

    return gst_opencv_display_sink_render(GST_BASE_SINK(sink), buf);
}

/* ─── Class init / instance init ─── */

static void
gst_opencv_display_sink_class_init(GstOpenCVDisplaySinkClass* klass) {
    GObjectClass *object_class = G_OBJECT_CLASS(klass);
    GstElementClass* element_class = GST_ELEMENT_CLASS(klass);
    GstBaseSinkClass* base_sink_class = GST_BASE_SINK_CLASS(klass);

    /* Override base sink vmethods */
    base_sink_class->get_caps = GST_DEBUG_FUNCPTR(gst_opencv_display_sink_get_caps);
    base_sink_class->set_caps = GST_DEBUG_FUNCPTR(gst_opencv_display_sink_set_caps);
    base_sink_class->start = GST_DEBUG_FUNCPTR(gst_opencv_display_sink_start);
    base_sink_class->stop = GST_DEBUG_FUNCPTR(gst_opencv_display_sink_stop);
    base_sink_class->render = GST_DEBUG_FUNCPTR(gst_opencv_display_sink_render);
    base_sink_class->propose_allocation = GST_DEBUG_FUNCPTR(gst_opencv_display_sink_propose_allocation);

    /* Element metadata */
    gst_element_class_set_static_metadata(
        element_class,
        "OpenCV Display Sink",
        "Sink/Video",
        "Display video frames using OpenCV imshow with resize pipeline",
        "OpenCV Sink Author"
    );

    /* Pad template */
    GstCaps* pad_caps = gst_caps_from_string(
        "video/x-raw, "
        "format=(string){RGB, BGR, RGBA, BGRA, RGBx, BGRx, xRGB, xBGR, "
        "GRAY8, GRAY16_LE, GRAY16_BE, "
        "I420, YV12, NV12, NV21}, "
        "width=(int)[1," G_STRINGIFY(MAX_WIDTH) "], "
        "height=(int)[1," G_STRINGIFY(MAX_HEIGHT) "], "
        "framerate=(fraction)[0/1, 60/1]");

    GstPadTemplate* sink_template = gst_pad_template_new("sink",
        GST_PAD_SINK, GST_PAD_ALWAYS, pad_caps);
    gst_element_class_add_pad_template(element_class, sink_template);
    gst_caps_unref(pad_caps);

    /* Use custom instance size for private data */
    /* Handled by G_DEFINE_TYPE_WITH_PRIVATE */

    gst_element_class_set_static_metadata(element_class,
        "OpenCV Display Sink",
        "Sink/Video",
        "Display video frames using OpenCV imshow with pipeline",
        "Wenjie Zhou");
}

static void
gst_opencv_display_sink_init(GstOpenCVDisplaySink* sink) {
    GstOpenCVDisplaySinkPrivate* priv = get_private(sink);

    /* Initialize private data */
    new (priv) GstOpenCVDisplaySinkPrivate();
    priv->input_width = 0;
    priv->input_height = 0;
    priv->output_width = 0;
    priv->output_height = 0;
    priv->caps_configured = false;
}

/* Ensure private struct size accounted for */
static void
gst_opencv_display_sink_finalize(GObject* object) {
    GstOpenCVDisplaySink* sink = GST_OPENCV_DISPLAY_SINK(object);
    GstOpenCVDisplaySinkPrivate* priv = get_private(sink);

    /* 析构 清空显示队列 销毁处理管道 销毁显示叠加层 销毁队列 */
    priv->display_queue.clear();
    priv->pipeline.clear();
    priv->overlays.clear();

    priv->~GstOpenCVDisplaySinkPrivate();

    G_OBJECT_CLASS(parent_class)->finalize(object);
}

static void
gst_opencv_display_sink_class_finalize(GstOpenCVDisplaySinkClass* klass) {
    GObjectClass* gobject_class = G_OBJECT_CLASS(klass);
    gobject_class->finalize = gst_opencv_display_sink_finalize;
}

/* ─── Plugin registration ─── */
/* 注册为插件element */

static gboolean
plugin_init(GstPlugin* plugin) {
    GST_DEBUG_CATEGORY_INIT(gst_opencv_display_sink_debug, "opencvdisplaysink", 0,
                            "OpenCV Display Sink element");

    return gst_element_register(plugin, "opencvdisplaysink", GST_RANK_NONE,
                                GST_TYPE_OPENCV_DISPLAY_SINK);
}

#ifndef PACKAGE
#define PACKAGE "opencvdisplaysink"
#endif

GST_PLUGIN_DEFINE(
    GST_VERSION_MAJOR,
    GST_VERSION_MINOR,
    opencvdisplaysink,
    "OpenCV Display Sink plugin",
    plugin_init,
    "1.0",
    "LGPL",
    "GStreamer",
    "https://gstreamer.freedesktop.org/"
)
