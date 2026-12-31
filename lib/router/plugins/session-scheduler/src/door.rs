// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The families a tier's door has refused, in the order they were first refused.
//!
//! A refused family is outside the scheduler's line: it has no request here until its client
//! retries. Its place is kept, so that a family refused later is not let in before it. The door
//! ([`crate::rotation`]) counts the families ahead of the one it judges as if they were in line.
//!
//! - A family's place is the time of its first refusal.
//! - It is kept for `keep` after the latest one. A family that comes back later starts anew.
//! - A family that has not tried for [`TRIES_WITHIN`] holds nobody up, but keeps its place.

use std::collections::BTreeSet;
use std::time::Duration;

use tokio::time::Instant;

use crate::IdMap;

/// A refused family counts as ahead of others for this long after its latest try: twice the longest
/// pause of a client that backs off to 30 s.
pub const TRIES_WITHIN: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug, PartialEq)]
struct Place {
    first: Instant,
    last: Instant,
}

/// One tier's refused families, by family id.
#[derive(Debug, Default)]
pub struct DoorLine {
    places: IdMap<String, Place>,
    /// The same families, first refused first.
    order: BTreeSet<(Instant, String)>,
}

impl DoorLine {
    /// How many families refused before `family` still try. All that do, if it has no place.
    pub fn ahead(&self, family: &str, now: Instant, keep: Duration) -> u64 {
        let first = self
            .places
            .get(family)
            .filter(|p| now.saturating_duration_since(p.last) <= keep)
            .map_or(now, |p| p.first);
        let own = (first, family.to_owned());
        let before = self.order.iter().take_while(|other| **other < own);
        before
            .filter(|(_, id)| {
                id != family && now.saturating_duration_since(self.places[id].last) <= TRIES_WITHIN
            })
            .count() as u64
    }

    /// `family` was refused now. With `most` families on the list, a new one gets no place.
    pub fn refused(&mut self, family: &str, now: Instant, keep: Duration, most: usize) {
        if let Some(p) = self.places.get_mut(family) {
            if now.saturating_duration_since(p.last) <= keep {
                p.last = now;
                return;
            }
            self.leave(family);
        }
        if self.places.len() < most {
            let place = Place {
                first: now,
                last: now,
            };
            self.places.insert(family.to_owned(), place);
            self.order.insert((now, family.to_owned()));
        }
    }

    /// `family` was let in.
    pub fn leave(&mut self, family: &str) {
        if let Some(p) = self.places.remove(family) {
            self.order.remove(&(p.first, family.to_owned()));
        }
    }

    /// Drop the families whose place is kept no longer.
    pub fn drop_gone(&mut self, now: Instant, keep: Duration) {
        let places = &mut self.places;
        self.order.retain(|(_, family)| {
            let kept = now.saturating_duration_since(places[family].last) <= keep;
            if !kept {
                places.remove(family);
            }
            kept
        });
    }

    pub fn len(&self) -> usize {
        self.places.len()
    }

    pub fn is_empty(&self) -> bool {
        self.places.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEEP: Duration = Duration::from_secs(180);

    #[tokio::test(start_paused = true)]
    async fn the_first_refused_is_first_while_it_tries() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let mut line = DoorLine::default();
        line.refused("a", at(0), KEEP, 10);
        line.refused("b", at(5), KEEP, 10);
        assert_eq!(line.ahead("a", at(6), KEEP), 0);
        assert_eq!(line.ahead("b", at(6), KEEP), 1);
        assert_eq!(line.ahead("new", at(6), KEEP), 2);
        // A later try does not move a's place.
        line.refused("a", at(40), KEEP, 10);
        assert_eq!(line.ahead("a", at(40), KEEP), 0);
        assert_eq!(line.ahead("b", at(100), KEEP), 1);
        // a has not tried for over a minute: it holds nobody up, and is still first when it is back.
        assert_eq!(line.ahead("b", at(101), KEEP), 0);
        line.refused("a", at(150), KEEP, 10);
        assert_eq!(line.ahead("a", at(150), KEEP), 0);
        assert_eq!(line.ahead("b", at(150), KEEP), 1);
        line.leave("a");
        assert_eq!(line.ahead("b", at(150), KEEP), 0);
        assert_eq!(line.len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_place_ends_and_the_list_is_bounded() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let mut line = DoorLine::default();
        line.refused("a", at(0), KEEP, 2);
        line.refused("b", at(170), KEEP, 2);
        line.refused("c", at(170), KEEP, 2);
        assert_eq!(line.len(), 2, "no place for c");
        // a comes back one second too late, before any sweep: it starts anew, behind b.
        assert_eq!(line.ahead("a", at(181), KEEP), 1);
        line.refused("a", at(181), KEEP, 2);
        assert_eq!(line.ahead("a", at(181), KEEP), 1);
        line.drop_gone(at(351), KEEP);
        assert_eq!(line.len(), 1, "b is gone");
        line.drop_gone(at(362), KEEP);
        assert!(line.is_empty() && line.order.is_empty());
    }
}
