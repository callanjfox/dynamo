// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use dynamo_router_protocol::columns::WorkerInfo;
use tokio::time::Instant;

/// Cached discovery inputs for one router. Workers appear and disappear as the
/// host processes registration updates; this does not probe worker health.
#[derive(Clone)]
pub struct RequestClassifierContext {
    block_size: Arc<AtomicU32>,
    workers: Arc<dyn Fn() -> Vec<WorkerInfo> + Send + Sync>,
    /// Replaces the tokio clock, when the host drives time.
    clock: Option<Arc<dyn Fn() -> Instant + Send + Sync>>,
}

impl RequestClassifierContext {
    /// The callback must return cached state without blocking I/O.
    pub fn new(
        block_size: u32,
        workers: impl Fn() -> Vec<WorkerInfo> + Send + Sync + 'static,
    ) -> Self {
        Self::with_shared_block_size(Arc::new(AtomicU32::new(block_size)), workers)
    }

    /// The host's constructor: see `host::request_classifier_context`.
    pub(crate) fn with_shared_block_size(
        block_size: Arc<AtomicU32>,
        workers: impl Fn() -> Vec<WorkerInfo> + Send + Sync + 'static,
    ) -> Self {
        Self {
            block_size,
            workers: Arc::new(workers),
            clock: None,
        }
    }

    /// The host's way to drive time: see `host::with_clock`.
    pub(crate) fn with_clock(mut self, now: impl Fn() -> Instant + Send + Sync + 'static) -> Self {
        self.clock = Some(Arc::new(now));
        self
    }

    /// The KV block size of the workers this context reports. A host that keeps one
    /// classifier while its worker pool is rebuilt changes it, so read it where it is used,
    /// not once when the classifier is built.
    pub fn block_size(&self) -> u32 {
        self.block_size.load(Ordering::Acquire)
    }

    pub fn workers(&self) -> Vec<WorkerInfo> {
        (self.workers)()
    }

    /// The time the host runs on: the clock of `ClassifyRequest::ingress_at` and of
    /// `ClassifyEvent::at`. A classifier that times its decisions reads it here and not from
    /// `Instant::now`, so that a test or a replay can drive its time.
    pub fn now(&self) -> Instant {
        self.clock.as_ref().map_or_else(Instant::now, |now| now())
    }
}

impl std::fmt::Debug for RequestClassifierContext {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RequestClassifierContext")
            .field("block_size", &self.block_size())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[tokio::test(start_paused = true)]
    async fn time_follows_the_host_clock_and_else_tokio() {
        let context = RequestClassifierContext::new(16, Vec::new);
        let start = context.now();
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(context.now(), start + Duration::from_secs(1));

        let driven = context.with_clock(move || start + Duration::from_secs(60));
        assert_eq!(driven.clone().now(), start + Duration::from_secs(60));
    }
}
