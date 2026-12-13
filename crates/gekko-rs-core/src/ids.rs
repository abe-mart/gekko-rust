//! Dense, typed identifiers (spec §4.3 "stable identifier independent of Python object identity").
//!
//! Each ID is a `u32` index assigned in declaration order. Distinct types prevent mixing,
//! e.g. a [`VariableId`] cannot be used where a [`ParameterId`] is expected.

use std::marker::PhantomData;

macro_rules! define_id {
    ($($(#[$m:meta])* $name:ident),* $(,)?) => {$(
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        pub struct $name(pub u32);

        impl $name {
            /// The index as `usize`.
            #[inline]
            pub fn index(self) -> usize { self.0 as usize }
        }

        impl Id for $name {
            #[inline]
            fn from_index(i: usize) -> Self {
                $name(u32::try_from(i).expect(concat!(stringify!($name), " overflow")))
            }
            #[inline]
            fn index(self) -> usize { self.0 as usize }
        }
    )*};
}

/// Common behavior of all typed IDs.
pub trait Id: Copy {
    /// Construct from a dense index.
    fn from_index(i: usize) -> Self;
    /// Dense index.
    fn index(self) -> usize;
}

define_id!(
    /// A decision or state variable.
    VariableId,
    /// A parameter (fixed or, later, a decision FV/MV).
    ParameterId,
    /// A named constant.
    ConstantId,
    /// A named intermediate (explicit definition, inlined into the graph).
    IntermediateId,
    /// A constraint (equation or inequality).
    EquationId,
    /// An objective term.
    ObjectiveId,
    /// An expression node in an [`crate::expr::ExprArena`].
    ExprId,
);

/// A vector indexed by a typed ID.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
pub struct IdVec<I, T> {
    items: Vec<T>,
    #[cfg_attr(feature = "serde", serde(skip))]
    _id: PhantomData<fn(I) -> I>,
}

impl<I: Id, T> Default for IdVec<I, T> {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            _id: PhantomData,
        }
    }
}

impl<I: Id, T> IdVec<I, T> {
    /// Empty vector.
    pub fn new() -> Self {
        Self::default()
    }
    /// Append and return the new ID.
    pub fn push(&mut self, item: T) -> I {
        let id = I::from_index(self.items.len());
        self.items.push(item);
        id
    }
    /// Number of items.
    pub fn len(&self) -> usize {
        self.items.len()
    }
    /// True when empty.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    /// Get by ID.
    pub fn get(&self, id: I) -> Option<&T> {
        self.items.get(id.index())
    }
    /// Iterate `(id, item)`.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (I, &T)> + '_ {
        self.items
            .iter()
            .enumerate()
            .map(|(i, t)| (I::from_index(i), t))
    }
    /// Iterate items.
    pub fn values(&self) -> std::slice::Iter<'_, T> {
        self.items.iter()
    }
    /// Underlying slice.
    pub fn as_slice(&self) -> &[T] {
        &self.items
    }
}

impl<I: Id, T> std::ops::Index<I> for IdVec<I, T> {
    type Output = T;
    fn index(&self, id: I) -> &T {
        &self.items[id.index()]
    }
}

impl<I: Id, T> std::ops::IndexMut<I> for IdVec<I, T> {
    fn index_mut(&mut self, id: I) -> &mut T {
        &mut self.items[id.index()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_dense_and_typed() {
        let mut v: IdVec<VariableId, &str> = IdVec::new();
        let a = v.push("a");
        let b = v.push("b");
        assert_eq!((a.0, b.0), (0, 1));
        assert_eq!(v[b], "b");
        let pairs: Vec<_> = v.iter().map(|(i, s)| (i.0, *s)).collect();
        assert_eq!(pairs, vec![(0, "a"), (1, "b")]);
    }

    #[test]
    fn get_and_is_empty_follow_the_pushed_items() {
        let mut v: IdVec<VariableId, f64> = IdVec::new();
        assert!(v.is_empty());
        let id = v.push(2.5);
        assert!(!v.is_empty());
        assert_eq!(v.get(id), Some(&2.5));
        assert_eq!(v.get(VariableId(7)), None);
    }
}
