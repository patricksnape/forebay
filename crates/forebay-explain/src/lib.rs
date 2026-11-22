//! `forebay plan explain`: what a sampling configuration costs to execute, measured by running the
//! real planner and resolver on a sample of items with their real index blobs, plus cheaper
//! alternatives and what each changes in the sampling distribution.
pub mod cost;
