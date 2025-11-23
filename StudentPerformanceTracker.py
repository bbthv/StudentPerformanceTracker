from dataclasses import dataclass
from typing import List, Optional, Tuple, Callable
import heapq
import random
import time
import copy

@dataclass
class Student:
    student_id: int
    student_name: str
    grade: float
    course_details: str = ""

    def __repr__(self):
        return f"Student(ID={self.student_id}, Name={self.student_name}, Grade={self.grade})"

class HashTableLP:
    def __init__(self, capacity: int = 101):
       
        self.capacity = capacity
        self.size = 0
        self._keys = [None] * self.capacity
        self._values = [None] * self.capacity
        self._deleted = object()  

    def _hash(self, key: int) -> int:
        return key % self.capacity

    def _probe(self, start: int, step: int) -> int:
        return (start + step) % self.capacity

    def insert(self, student: Student) -> bool:
        """Insert student into hash table. If student_id exists, update record.
           Returns True if inserted or updated, False if table full."""
        if self.size >= self.capacity * 0.7:
            self._resize(self.capacity * 2 + 1)
        idx = self._hash(student.student_id)
        step = 0
        first_deleted_slot = None
        while step < self.capacity:
            probe = self._probe(idx, step)
            key = self._keys[probe]
            if key is None:
                
                target = first_deleted_slot if first_deleted_slot is not None else probe
                self._keys[target] = student.student_id
                self._values[target] = student
                self.size += 1
                return True
            elif key is self._deleted:
                
                if first_deleted_slot is None:
                    first_deleted_slot = probe
            elif key == student.student_id:
                
                self._values[probe] = student
                return True
            step += 1
        
        return False

    def search_by_id(self, student_id: int) -> Optional[Student]:
        idx = self._hash(student_id)
        step = 0
        while step < self.capacity:
            probe = self._probe(idx, step)
            key = self._keys[probe]
            if key is None:
                return None
            if key is self._deleted:
                step += 1
                continue
            if key == student_id:
                return self._values[probe]
            step += 1
        return None

    def delete(self, student_id: int) -> bool:
        idx = self._hash(student_id)
        step = 0
        while step < self.capacity:
            probe = self._probe(idx, step)
            key = self._keys[probe]
            if key is None:
                return False
            if key is not self._deleted and key == student_id:
                # mark deleted
                self._keys[probe] = self._deleted
                self._values[probe] = None
                self.size -= 1
                return True
            step += 1
        return False

    def all_records(self) -> List[Student]:
        """Return a list of all stored student records (in arbitrary hash order)."""
        return [v for k, v in zip(self._keys, self._values) if k is not None and k is not self._deleted]

    def _resize(self, new_capacity: int):
        old_items = self.all_records()
        self.capacity = int(new_capacity)
        self._keys = [None] * self.capacity
        self._values = [None] * self.capacity
        self.size = 0
        for student in old_items:
            self.insert(student)

    def __repr__(self):
        items = self.all_records()
        return f"HashTableLP(cap={self.capacity}, size={self.size}, items={items})"

def sequential_search_by_id(records: List[Student], student_id: int) -> Optional[Student]:
    """Linear search over list of Student objects by student_id"""
    for s in records:
        if s.student_id == student_id:
            return s
    return None

def sequential_search_by_name(records: List[Student], name: str) -> List[Student]:
    """Return all students whose name matches (case-insensitive exact match)"""
    name_lower = name.strip().lower()
    return [s for s in records if s.student_name.strip().lower() == name_lower]

def binary_search_by_id(sorted_records: List[Student], student_id: int) -> Optional[Student]:
    """Binary search expects sorted_records sorted by student_id"""
    lo, hi = 0, len(sorted_records) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        mid_id = sorted_records[mid].student_id
        if mid_id == student_id:
            return sorted_records[mid]
        elif mid_id < student_id:
            lo = mid + 1
        else:
            hi = mid - 1
    return None

def bubble_sort(records: List[Student]) -> List[Student]:
    arr = records.copy()
    n = len(arr)
    for i in range(n):
        swapped = False
        for j in range(0, n - i - 1):
            if arr[j].grade < arr[j + 1].grade:  # descending
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                swapped = True
        if not swapped:
            break
    return arr

def insertion_sort(records: List[Student]) -> List[Student]:
    arr = records.copy()
    for i in range(1, len(arr)):
        key = arr[i]
        j = i - 1
        while j >= 0 and arr[j].grade < key.grade:  # descending
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key
    return arr

def merge_sort(records: List[Student]) -> List[Student]:
    if len(records) <= 1:
        return records.copy()
    mid = len(records) // 2
    left = merge_sort(records[:mid])
    right = merge_sort(records[mid:])
    # merge left and right (descending)
    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i].grade >= right[j].grade:
            merged.append(left[i]); i += 1
        else:
            merged.append(right[j]); j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged

def quick_sort(records: List[Student]) -> List[Student]:
    arr = records.copy()
    def _quick(a, lo, hi):
        if lo < hi:
            p = _partition(a, lo, hi)
            _quick(a, lo, p - 1)
            _quick(a, p + 1, hi)
    def _partition(a, lo, hi):
        pivot = a[hi].grade
        i = lo - 1
        for j in range(lo, hi):
            if a[j].grade >= pivot:  # descending
                i += 1
                a[i], a[j] = a[j], a[i]
        a[i + 1], a[hi] = a[hi], a[i + 1]
        return i + 1
    _quick(arr, 0, len(arr) - 1)
    return arr

def heap_sort_rank(records: List[Student]) -> List[Student]:
    # copy and use heap, return ranked list descending
    heap = [(-s.grade, s.student_id, s) for s in records]
    heapq.heapify(heap)
    ranked = []
    while heap:
        _, _, s = heapq.heappop(heap)
        ranked.append(s)
    return ranked

def compare_sorting_complexities(records: List[Student], algorithms: List[Tuple[str, Callable[[List[Student]], List[Student]]]], repeats: int = 3):
    """Run each sorting algorithm on copies of the same data and measure elapsed time."""
    results = {}
    for name, func in algorithms:
        # measure average runtime over 'repeats' runs
        times = []
        for _ in range(repeats):
            data = copy.deepcopy(records)
            t0 = time.perf_counter()
            func(data)
            t1 = time.perf_counter()
            times.append(t1 - t0)
        avg_time = sum(times) / len(times)
        results[name] = avg_time
    return results


class StudentPerformanceTracker:
    def __init__(self):
        self.hash_table = HashTableLP(capacity=211)  
        
        self.student_array: List[Student] = []

    def add_student(self, student: Student) -> bool:
        ok = self.hash_table.insert(student)
        
        replaced = False
        for i, s in enumerate(self.student_array):
            if s.student_id == student.student_id:
                self.student_array[i] = student
                replaced = True
                break
        if not replaced:
            self.student_array.append(student)
        return ok

    def remove_student(self, student_id: int) -> bool:
        ok = self.hash_table.delete(student_id)
        if ok:
            self.student_array = [s for s in self.student_array if s.student_id != student_id]
        return ok

    def search_sequential_by_id(self, student_id: int) -> Optional[Student]:

        return sequential_search_by_id(self.student_array, student_id)

    def search_sequential_by_name(self, name: str) -> List[Student]:
        return sequential_search_by_name(self.student_array, name)

    def search_binary_by_id(self, student_id: int) -> Optional[Student]:
    
        arr_sorted = sorted(self.student_array, key=lambda s: s.student_id)
        return binary_search_by_id(arr_sorted, student_id)

    def sort_records(self, algorithm: str) -> List[Student]:
        alg = algorithm.strip().lower()
        if alg == "bubble":
            return bubble_sort(self.student_array)
        if alg == "insertion":
            return insertion_sort(self.student_array)
        if alg == "merge":
            return merge_sort(self.student_array)
        if alg == "quick":
            return quick_sort(self.student_array)
        raise ValueError("Unknown sorting algorithm. Choose 'bubble', 'insertion', 'merge', or 'quick'.")

    def rank_students(self) -> List[Student]:
        return heap_sort_rank(self.student_array)

    def compare_sorts(self):
        algs = [
            ("bubble", bubble_sort),
            ("insertion", insertion_sort),
            ("merge", merge_sort),
            ("quick", quick_sort),
        ]
        return compare_sorting_complexities(self.student_array, algs)

    def get_all_students_from_hash(self) -> List[Student]:
        return self.hash_table.all_records()


def demo():
    print("=== Student Performance Tracker Demo ===\n")
    tracker = StudentPerformanceTracker()

  
    sample_students = [
        Student(201, "Alice", 78.5, "DSA"),
        Student(105, "Bob", 91.0, "Maths"),
        Student(312, "Carol", 85.0, "ML"),
        Student(278, "David", 66.0, "OS"),
        Student(150, "Eve", 92.5, "DB"),
        Student(199, "Fay", 85.0, "Networks"),
        Student(210, "Grace", 88.0, "AI"),
    ]

    for s in sample_students:
        tracker.add_student(s)

    print("Hash table records (arbitrary order):")
    print(tracker.get_all_students_from_hash(), "\n")

    print("Student array (as inserted):")
    print(tracker.student_array, "\n")

    
    print("Sequential search by ID 312:")
    print(tracker.search_sequential_by_id(312))
    print("Sequential search by name 'Eve':")
    print(tracker.search_sequential_by_name("Eve"), "\n")

  
    print("Binary search by ID 150 (on sorted-by-ID copy):")
    print(tracker.search_binary_by_id(150), "\n")

    
    for alg in ["bubble", "insertion", "merge", "quick"]:
        sorted_list = tracker.sort_records(alg)
        print(f"Top 3 after {alg.title()} Sort:", sorted_list[:3])

    print("\nRanking by performance (Heap Sort):")
    ranked = tracker.rank_students()
    for i, s in enumerate(ranked, 1):
        print(f"Rank {i}: {s}")

    print("\nEmpirical sorting runtime comparison (average over small repeats):")
    
    large_dataset = []
    for i in range(300):
        sid = 1000 + i
        large_dataset.append(Student(sid, f"Student{i}", random.uniform(0, 100), "CourseX"))

    old_array = tracker.student_array
    tracker.student_array = large_dataset
    times = tracker.compare_sorts()
    tracker.student_array = old_array
    for name, t in times.items():
        print(f"{name.title()} Sort avg time: {t:.6f} sec")

    print("\nDemonstrating hash insert/update & delete:")
    s_new = Student(105, "Bob", 93.0, "Maths")  
    tracker.add_student(s_new)  
    print("After updating Bob's grade via insert with same ID:")
    print("Hash lookup (105):", tracker.hash_table.search_by_id(105))
    print("Sequential lookup (105):", tracker.search_sequential_by_id(105))

    print("\nDeleting student with ID 278 (David):", tracker.remove_student(278))
    print("Lookup after delete (278):", tracker.hash_table.search_by_id(278))
    print("\nFinal hash table snapshot:")
    print(tracker.get_all_students_from_hash())

    print("\n=== Demo complete ===")

if __name__ == "__main__":
    demo()
