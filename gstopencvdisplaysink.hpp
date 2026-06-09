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

 #ifndef __GST_OPENCV_DISPLAY_SINK_H__
#define __GST_OPENCV_DISPLAY_SINK_H__

#include <gst/gst.h>
#include <gst/video/video.h>
#include <gst/video/video-format.h>
#include <gst/base/gstbasesink.h>

G_BEGIN_DECLS

/* ─── GstOpenCVDisplaySink ─── */
/* OpenCV display element */

#define GST_TYPE_OPENCV_DISPLAY_SINK \
    (gst_opencv_display_sink_get_type())
#define GST_OPENCV_DISPLAY_SINK(obj) \
    (G_TYPE_CHECK_INSTANCE_CAST((obj), GST_TYPE_OPENCV_DISPLAY_SINK, GstOpenCVDisplaySink))
#define GST_OPENCV_DISPLAY_SINK_CLASS(klass) \
    (G_TYPE_CHECK_CLASS_CAST((klass), GST_TYPE_OPENCV_DISPLAY_SINK, GstOpenCVDisplaySinkClass))
#define GST_IS_OPENCV_DISPLAY_SINK(obj) \
    (G_TYPE_CHECK_INSTANCE_TYPE((obj), GST_TYPE_OPENCV_DISPLAY_SINK))
#define GST_IS_OPENCV_DISPLAY_SINK_CLASS(klass) \
    (G_TYPE_CHECK_CLASS_TYPE((klass),GST_TYPE_OPENCV_DISPLAY_SINK))

typedef struct _GstOpenCVDisplaySink GstOpenCVDisplaySink;
typedef struct _GstOpenCVDisplaySinkClass GstOpenCVDisplaySinkClass;

struct _GstOpenCVDisplaySink {
    GstBaseSink parent;
};

struct _GstOpenCVDisplaySinkClass {
    GstBaseSinkClass parent_class;
};

GType gst_opencv_display_sink_get_type (void);

GST_ELEMENT_REGISTER_DECLARE (opencvdisplaysink);

G_END_DECLS

#endif /* __GST_OPENCV_DISPLAY_SINK_H__ */
